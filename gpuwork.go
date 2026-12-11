// Package gpuwork classifies what a GPU was doing from DCGM samples.
//
// OpenCost measures GPU usage with one series, DCGM_FI_PROF_GR_ENGINE_ACTIVE
// (DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO from dcgm-exporter 4.9.0 on) and reports
// it as gpuUsageAverage. That series answers "was the graphics engine
// running". For LLM serving it reads above 90% whenever the batch is non-empty,
// whatever the load, so it cannot separate a GPU that is working from one that
// is merely allocated. See opencost/opencost#4260, #3915 and #4118.
//
// This package reads the other DCGM fields dcgm-exporter already exports and
// classifies each sample as idle, allocated-but-idle, memory-bound or
// compute-bound. It uses only the standard library and no DCGM metric name, so
// it works the same for either data source and does not care what the exporter
// calls a field.
//
// # Which fields it needs
//
// Tensor activity, DRAM activity and board power are in dcgm-exporter's default
// counters file, so a stock install exports them. SM activity is commented out
// there and has to be enabled by the operator, which is why it is optional: a
// field that is not reported arrives as zero and only removes one of the three
// signals used to decide whether the device was working. Power is the same, and
// the power check stays off until a floor is supplied.
//
// # Calibrating the thresholds
//
// DefaultOptions holds placeholders. They are meant to be replaced by measured
// values, which is the empirical half of the work:
//
//  1. Hold a device idle for a known period and record its power. The floor is
//     a low percentile of that window, not its mean, because idle power drifts.
//  2. Run a light workload and a heavy one on the same device and record GR,
//     tensor, DRAM and power for both.
//  3. Choose PipeActive between the noise floor of the idle window and the
//     lowest pipe value in the light workload, and IdlePower between the idle
//     window and the light workload's power.
//  4. Report the classification error on a held-out window. A classifier that
//     has not been checked against a workload whose behaviour was known in
//     advance is a guess with a doc comment.
//
// The fixtures under testdata are synthetic. They encode a documented physical
// story per row so the rules can be tested without a GPU; they are not
// evidence that the thresholds are right.
package gpuwork

import (
	"bufio"
	"encoding/csv"
	"fmt"
	"io"
	"strconv"
	"strings"
	"time"
)

// Sample is one DCGM observation of one GPU. Ratios are 0..1, the unit
// dcgm-exporter exports. Power is watts and FBUsed is bytes. A zero means the
// field was not reported, which is why the power check is opt-in.
type Sample struct {
	Time   time.Time
	GR     float64 // graphics engine active
	Tensor float64 // tensor pipe active
	DRAM   float64 // device memory interface active
	SM     float64 // SM has at least one warp assigned
	Power  float64 // board power
	FBUsed float64 // framebuffer used
}

// Series is one device over one window. Reserved says whether a container held
// the device, which is the state OpenCost bills for; without it a quiet GPU and
// a quiet but paid-for GPU are the same thing.
type Series struct {
	Device   string
	Reserved bool
	Samples  []Sample
}

// State is what one sample shows the device doing.
type State int

const (
	// Idle: no pipe is working and the device is not drawing work power.
	Idle State = iota
	// AllocatedIdle: as Idle, but a container holds the device. This is the
	// state that costs money and produces nothing.
	AllocatedIdle
	// MemoryBound: working, with the memory interface the busiest pipe. LLM
	// decode looks like this.
	MemoryBound
	// ComputeBound: working, with the tensor pipe the busiest. Prefill and
	// training look like this.
	ComputeBound
	// BusyOther: working by power alone, or with no pipe clearly dominant.
	// NVLink- or PCIe-bound phases land here.
	BusyOther
)

func (s State) String() string {
	switch s {
	case Idle:
		return "idle"
	case AllocatedIdle:
		return "allocated-idle"
	case MemoryBound:
		return "memory-bound"
	case ComputeBound:
		return "compute-bound"
	case BusyOther:
		return "busy-other"
	}
	return "unknown"
}

// Options are the thresholds the classifier applies. See the package comment
// for how to calibrate them.
type Options struct {
	// PipeActive is the ratio at or above which a pipe counts as working.
	PipeActive float64
	// IdlePower is the device's idle power floor in watts. Zero disables the
	// power check, which is what to use when no floor has been measured.
	IdlePower float64
	// PowerMargin is how far above IdlePower, as a fraction, a sample must sit
	// before power alone counts as work.
	PowerMargin float64
	// SaturatedGR and LowTensor define the "busy but not productive" sample
	// #3915 describes: the engine reads saturated while the tensor pipe is
	// mostly idle.
	SaturatedGR float64
	LowTensor   float64
}

// DefaultOptions returns the placeholder thresholds. They classify the
// fixtures correctly and nothing else; replace them with measured values.
func DefaultOptions() Options {
	return Options{
		PipeActive:  0.05,
		PowerMargin: 0.15,
		SaturatedGR: 0.90,
		LowTensor:   0.20,
	}
}

// Classify returns the state of one sample. Exported so a caller can inspect a
// single scrape, and so the rules can be tested one at a time.
func (o Options) Classify(s Sample, reserved bool) State {
	pipes := max(s.Tensor, s.DRAM, s.SM)
	powerWorking := o.IdlePower > 0 && s.Power > o.IdlePower*(1+o.PowerMargin)

	if pipes < o.PipeActive && !powerWorking {
		if reserved {
			return AllocatedIdle
		}
		return Idle
	}

	// Working, but a pipe is only a bottleneck when it is above the noise
	// floor. SM activity on its own is not one: SM util counts warps assigned,
	// which rises with occupancy whatever the pipes are doing.
	if pipes < o.PipeActive || (s.Tensor < o.PipeActive && s.DRAM < o.PipeActive) {
		return BusyOther
	}
	if s.Tensor >= s.DRAM {
		return ComputeBound
	}
	return MemoryBound
}

// Window is what one device did over one Series. Durations are weighted by the
// interval between samples, so a gap-free 60s series is 60s of classification
// whatever the scrape interval was.
type Window struct {
	Device   string
	Reserved bool
	Samples  int
	Duration time.Duration

	Idle          time.Duration
	AllocatedIdle time.Duration
	MemoryBound   time.Duration
	ComputeBound  time.Duration
	BusyOther     time.Duration

	// GRMean is the mean graphics-engine ratio: what gpuUsageAverage reports
	// today. It is here to compare against, not to decide anything.
	GRMean float64
	// WorkRatio is the share of the window in which the device was doing
	// anything at all.
	WorkRatio float64
	// AllocatedIdleRatio is the share of the window in which a reserved device
	// did nothing.
	AllocatedIdleRatio float64
	// ComputeShare is the compute-bound share of working time: 1 for a pure
	// training or prefill window, near 0 for pure decode.
	ComputeShare float64
	// GRSaturated is the share of samples where the engine read saturated
	// while the tensor pipe was mostly idle, the failure mode #3915 reports.
	GRSaturated float64
	// PowerUsed reports whether the power check was on.
	PowerUsed bool
}

// Summarize classifies every sample of one device and returns the window.
func Summarize(s Series, o Options) Window {
	w := Window{Device: s.Device, Reserved: s.Reserved, Samples: len(s.Samples), PowerUsed: o.IdlePower > 0}
	if len(s.Samples) == 0 {
		return w
	}

	var grSum float64
	var saturated int

	for i, sample := range s.Samples {
		d := interval(s.Samples, i)
		w.Duration += d

		switch o.Classify(sample, s.Reserved) {
		case Idle:
			w.Idle += d
		case AllocatedIdle:
			w.AllocatedIdle += d
		case MemoryBound:
			w.MemoryBound += d
		case ComputeBound:
			w.ComputeBound += d
		case BusyOther:
			w.BusyOther += d
		}

		grSum += sample.GR
		if sample.GR >= o.SaturatedGR && sample.Tensor < o.LowTensor {
			saturated++
		}
	}

	working := w.MemoryBound + w.ComputeBound + w.BusyOther
	w.GRMean = grSum / float64(len(s.Samples))
	w.WorkRatio = share(working, w.Duration)
	w.AllocatedIdleRatio = share(w.AllocatedIdle, w.Duration)
	w.ComputeShare = share(w.ComputeBound, w.ComputeBound+w.MemoryBound)
	w.GRSaturated = float64(saturated) / float64(len(s.Samples))
	return w
}

// interval is the time sample i stands for: the gap to the next sample, and for
// the last sample the gap from the one before it. A single-sample series stands
// for one second, which keeps a one-scrape window from reading as zero.
func interval(samples []Sample, i int) time.Duration {
	switch {
	case i+1 < len(samples):
		if d := samples[i+1].Time.Sub(samples[i].Time); d > 0 {
			return d
		}
	case i > 0:
		if d := samples[i].Time.Sub(samples[i-1].Time); d > 0 {
			return d
		}
	}
	return time.Second
}

func share(part, whole time.Duration) float64 {
	if whole <= 0 {
		return 0
	}
	return float64(part) / float64(whole)
}

// LoadCSV reads a fixture: comment lines starting with '#' may carry
// "device=NAME" and "reserved=true|false", and the first non-comment line is a
// header naming the columns. Timestamps are seconds from the first sample.
func LoadCSV(r io.Reader) (Series, error) {
	var s Series
	sc := bufio.NewScanner(r)

	var data strings.Builder
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "#") {
			body := strings.TrimSpace(strings.TrimPrefix(line, "#"))
			if v, ok := strings.CutPrefix(body, "device="); ok {
				s.Device = v
			}
			if v, ok := strings.CutPrefix(body, "reserved="); ok {
				s.Reserved = v == "true"
			}
			continue
		}
		if strings.TrimSpace(line) == "" {
			continue
		}
		data.WriteString(line)
		data.WriteByte('\n')
	}
	if err := sc.Err(); err != nil {
		return Series{}, err
	}

	rows, err := csv.NewReader(strings.NewReader(data.String())).ReadAll()
	if err != nil {
		return Series{}, err
	}
	if len(rows) < 2 {
		return Series{}, fmt.Errorf("gpuwork: no samples")
	}

	t0 := time.Unix(0, 0)
	for i, row := range rows[1:] {
		if len(row) != 7 {
			return Series{}, fmt.Errorf("gpuwork: row %d has %d columns, want 7", i+1, len(row))
		}
		vals := make([]float64, 7)
		for j, cell := range row {
			v, err := strconv.ParseFloat(strings.TrimSpace(cell), 64)
			if err != nil {
				return Series{}, fmt.Errorf("gpuwork: row %d column %d: %w", i+1, j, err)
			}
			vals[j] = v
		}
		s.Samples = append(s.Samples, Sample{
			Time:   t0.Add(time.Duration(vals[0] * float64(time.Second))),
			GR:     vals[1],
			Tensor: vals[2],
			DRAM:   vals[3],
			SM:     vals[4],
			Power:  vals[5],
			FBUsed: vals[6],
		})
	}
	return s, nil
}
