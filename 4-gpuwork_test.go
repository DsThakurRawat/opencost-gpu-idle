package gpuwork

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func load(t *testing.T, name string) Series {
	t.Helper()
	f, err := os.Open(filepath.Join("testdata", name))
	if err != nil {
		t.Fatalf("open fixture: %v", err)
	}
	defer f.Close()
	s, err := LoadCSV(f)
	if err != nil {
		t.Fatalf("load fixture %s: %v", name, err)
	}
	return s
}

// fixtureOptions is DefaultOptions with the idle power floor the fixtures were
// written against: a device sitting at 12W is idle, a serving device at 300W is
// not.
func fixtureOptions() Options {
	o := DefaultOptions()
	o.IdlePower = 12
	return o
}

func closeTo(got, want, tol float64) bool {
	return math.Abs(got-want) <= tol
}

func TestClassify(t *testing.T) {
	o := fixtureOptions()

	tests := map[string]struct {
		sample   Sample
		reserved bool
		noPower  bool
		want     State
	}{
		"idle device, nothing reserved": {
			sample: Sample{GR: 0.01, DRAM: 0.01, SM: 0.02, Power: 11.5},
			want:   Idle,
		},
		"idle device, reserved": {
			sample:   Sample{GR: 0.01, DRAM: 0.01, SM: 0.02, Power: 11.5},
			reserved: true,
			want:     AllocatedIdle,
		},
		"decode: saturated engine, busy DRAM, idle tensor": {
			sample:   Sample{GR: 0.97, Tensor: 0.04, DRAM: 0.58, SM: 0.38, Power: 298},
			reserved: true,
			want:     MemoryBound,
		},
		"prefill: busy tensor": {
			sample:   Sample{GR: 0.98, Tensor: 0.88, DRAM: 0.64, SM: 0.82, Power: 385},
			reserved: true,
			want:     ComputeBound,
		},
		"tensor above DRAM wins even when both are busy": {
			sample: Sample{Tensor: 0.61, DRAM: 0.60, SM: 0.50, Power: 300},
			want:   ComputeBound,
		},
		"power above the floor with no pipe activity is still work": {
			sample: Sample{GR: 0.02, Tensor: 0.01, DRAM: 0.02, SM: 0.01, Power: 90},
			want:   BusyOther,
		},
		"same sample with the power check off reads idle": {
			sample:  Sample{GR: 0.02, Tensor: 0.01, DRAM: 0.02, SM: 0.01, Power: 90},
			noPower: true,
			want:    Idle,
		},
		"a pipe at the noise floor is not work": {
			sample: Sample{GR: 0.03, Tensor: 0.0, DRAM: 0.049, SM: 0.01, Power: 12},
			want:   Idle,
		},
	}

	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			opts := o
			if tc.noPower {
				opts.IdlePower = 0
			}
			if got := opts.Classify(tc.sample, tc.reserved); got != tc.want {
				t.Errorf("Classify() = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestSummarizeFixtures(t *testing.T) {
	o := fixtureOptions()

	tests := map[string]struct {
		fixture string
		check   func(t *testing.T, w Window)
	}{
		"idle": {
			fixture: "idle.csv",
			check: func(t *testing.T, w Window) {
				if w.WorkRatio != 0 || w.Idle != w.Duration {
					t.Errorf("want an entirely idle window, got %+v", w)
				}
				if w.AllocatedIdleRatio != 0 {
					t.Errorf("an unreserved device must not report allocated-idle time, got %v", w.AllocatedIdleRatio)
				}
			},
		},
		"allocated-idle": {
			fixture: "allocated-idle.csv",
			check: func(t *testing.T, w Window) {
				if w.WorkRatio != 0 {
					t.Errorf("want no work, got %v", w.WorkRatio)
				}
				if w.AllocatedIdleRatio != 1 {
					t.Errorf("want the whole window allocated-idle, got %v", w.AllocatedIdleRatio)
				}
			},
		},
		"decode": {
			fixture: "decode.csv",
			check: func(t *testing.T, w Window) {
				if !closeTo(w.WorkRatio, 1, 0.001) {
					t.Errorf("want the device working throughout, got %v", w.WorkRatio)
				}
				if w.MemoryBound != w.Duration {
					t.Errorf("want every sample memory-bound, got %v", w)
				}
				if w.ComputeShare > 0.001 {
					t.Errorf("decode has no compute-bound time, got %v", w.ComputeShare)
				}
			},
		},
		"prefill": {
			fixture: "prefill.csv",
			check: func(t *testing.T, w Window) {
				if w.ComputeBound != w.Duration {
					t.Errorf("want every sample compute-bound, got %v", w)
				}
				if w.ComputeShare != 1 {
					t.Errorf("want compute share 1, got %v", w.ComputeShare)
				}
			},
		},
		"drain": {
			fixture: "drain.csv",
			check: func(t *testing.T, w Window) {
				if !closeTo(w.WorkRatio, 0.5, 0.02) {
					t.Errorf("want half the window working, got %v", w.WorkRatio)
				}
				if !closeTo(w.AllocatedIdleRatio, 0.5, 0.02) {
					t.Errorf("want half the window allocated-idle, got %v", w.AllocatedIdleRatio)
				}
			},
		},
		"noisy": {
			fixture: "noisy.csv",
			check: func(t *testing.T, w Window) {
				if !closeTo(w.WorkRatio, 53.0/60.0, 0.01) {
					t.Errorf("want seven dropped scrapes counted as idle, got %v", w.WorkRatio)
				}
			},
		},
	}

	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			w := Summarize(load(t, tc.fixture), o)
			if w.Samples != 60 {
				t.Fatalf("want 60 samples, got %d", w.Samples)
			}
			if w.Duration != 60*time.Second {
				t.Fatalf("want a 60s window, got %v", w.Duration)
			}
			tc.check(t, w)
		})
	}
}

// TestGRSaturationIsInvisibleToUsage is the point of the package. On the decode
// fixture, the number OpenCost reports today reads saturated, and the tensor
// pipe is nearly unused. That is the failure mode opencost#3915 measured.
func TestGRSaturationIsInvisibleToUsage(t *testing.T) {
	w := Summarize(load(t, "decode.csv"), fixtureOptions())

	if w.GRMean < 0.95 {
		t.Fatalf("fixture should read saturated, got GR mean %v", w.GRMean)
	}
	if w.GRSaturated < 0.99 {
		t.Errorf("want every sample flagged as engine-saturated with an idle tensor pipe, got %v", w.GRSaturated)
	}
	if w.ComputeShare > 0.001 {
		t.Errorf("want no compute-bound time, got %v", w.ComputeShare)
	}
}

// TestMultiDeviceImbalance shows why the classification is per device. Averaged
// across a pod's eight GPUs, one working device and seven allocated-idle ones
// look like a lightly loaded pod; per device, the idle ones are visible.
func TestMultiDeviceImbalance(t *testing.T) {
	o := fixtureOptions()
	decode := load(t, "decode.csv")
	idle := load(t, "allocated-idle.csv")

	series := make([]Series, 8)
	for i := range series {
		src := idle
		if i == 0 {
			src = decode
		}
		series[i] = Series{Device: string(rune('a' + i)), Reserved: true, Samples: src.Samples}
	}

	var grTotal float64
	var idleDevices int
	for _, s := range series {
		w := Summarize(s, o)
		grTotal += w.GRMean
		if w.AllocatedIdleRatio == 1 {
			idleDevices++
		}
	}

	if idleDevices != 7 {
		t.Errorf("want 7 of 8 devices reported allocated-idle, got %d", idleDevices)
	}
	if mean := grTotal / 8; mean > 0.13 {
		t.Errorf("the pod mean should look like a lightly loaded pod, got %v", mean)
	}
}

// TestIntervalWeighting checks that uneven scrape gaps are weighted by time
// rather than by sample count, so a slow scrape does not overweight a state.
func TestIntervalWeighting(t *testing.T) {
	o := fixtureOptions()
	base := time.Unix(0, 0)
	busy := Sample{GR: 0.97, Tensor: 0.04, DRAM: 0.6, SM: 0.4, Power: 300}
	quiet := Sample{GR: 0.01, DRAM: 0.01, SM: 0.02, Power: 11}

	// Four samples 30s apart: 60s busy, then 60s quiet.
	s := Series{Reserved: true, Samples: []Sample{
		{Time: base, GR: busy.GR, Tensor: busy.Tensor, DRAM: busy.DRAM, SM: busy.SM, Power: busy.Power},
		{Time: base.Add(30 * time.Second), GR: busy.GR, Tensor: busy.Tensor, DRAM: busy.DRAM, SM: busy.SM, Power: busy.Power},
		{Time: base.Add(60 * time.Second), GR: quiet.GR, Tensor: quiet.Tensor, DRAM: quiet.DRAM, SM: quiet.SM, Power: quiet.Power},
		{Time: base.Add(90 * time.Second), GR: quiet.GR, Tensor: quiet.Tensor, DRAM: quiet.DRAM, SM: quiet.SM, Power: quiet.Power},
	}}

	w := Summarize(s, o)
	if !closeTo(w.WorkRatio, 0.5, 0.001) {
		t.Errorf("want half the time working, got %v", w.WorkRatio)
	}
	if !closeTo(w.GRMean, 0.49, 0.01) {
		t.Errorf("GR mean is per sample, want 0.49, got %v", w.GRMean)
	}
}

func TestLoadCSVReadsMetadata(t *testing.T) {
	s := load(t, "drain.csv")
	if s.Device != "GPU-fixture-drain" {
		t.Errorf("want device from the comment header, got %q", s.Device)
	}
	if !s.Reserved {
		t.Error("want reserved=true from the comment header")
	}
	if len(s.Samples) != 60 {
		t.Errorf("want 60 samples, got %d", len(s.Samples))
	}
	if s.Samples[1].Time.Sub(s.Samples[0].Time) != time.Second {
		t.Errorf("want a one second step, got %v", s.Samples[1].Time.Sub(s.Samples[0].Time))
	}
}

func TestLoadCSVRejectsBadRows(t *testing.T) {
	for name, body := range map[string]string{
		"no samples":      "t_seconds,gr,tensor,dram,sm,power_w,fb_used_bytes\n",
		"short row":       "t_seconds,gr,tensor,dram,sm,power_w,fb_used_bytes\n0,0.1,0.2\n",
		"unparsable cell": "t_seconds,gr,tensor,dram,sm,power_w,fb_used_bytes\n0,x,0.2,0.3,0.4,5,6\n",
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := LoadCSV(strings.NewReader(body)); err == nil {
				t.Error("want an error")
			}
		})
	}
}
