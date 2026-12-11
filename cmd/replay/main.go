// Command replay classifies DCGM fixture files and prints one row per device.
//
// It exists so the classifier can be demonstrated without a GPU: point it at a
// directory of CSVs in the format gpuwork.LoadCSV reads, or at individual
// files.
//
//	go run ./cmd/replay -idle-power 12 testdata
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"text/tabwriter"
	"time"

	"github.com/DsThakurRawat/opencost-gpu-idle"
)

func main() {
	idlePower := flag.Float64("idle-power", 0, "measured idle power floor in watts; 0 disables the power check")
	flag.Parse()

	paths, err := expand(flag.Args())
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if len(paths) == 0 {
		fmt.Fprintln(os.Stderr, "usage: replay [-idle-power W] <file.csv | directory>...")
		os.Exit(2)
	}

	opts := gpuwork.DefaultOptions()
	opts.IdlePower = *idlePower

	tw := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "DEVICE\tSAMPLES\tWINDOW\tGR MEAN\tWORK\tALLOC-IDLE\tCOMPUTE SHARE\tGR SATURATED\tDOMINANT")
	for _, p := range paths {
		s, err := read(p)
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s: %v\n", p, err)
			os.Exit(1)
		}
		w := gpuwork.Summarize(s, opts)
		fmt.Fprintf(tw, "%s\t%d\t%s\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%s\n",
			w.Device, w.Samples, w.Duration.Round(time.Second), w.GRMean,
			w.WorkRatio, w.AllocatedIdleRatio, w.ComputeShare, w.GRSaturated, dominant(w))
	}
	if err := tw.Flush(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func read(path string) (gpuwork.Series, error) {
	f, err := os.Open(path)
	if err != nil {
		return gpuwork.Series{}, err
	}
	defer f.Close()
	return gpuwork.LoadCSV(f)
}

// expand accepts files and directories and returns the CSVs in a stable order.
func expand(args []string) ([]string, error) {
	var out []string
	for _, arg := range args {
		info, err := os.Stat(arg)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			out = append(out, arg)
			continue
		}
		matches, err := filepath.Glob(filepath.Join(arg, "*.csv"))
		if err != nil {
			return nil, err
		}
		out = append(out, matches...)
	}
	sort.Strings(out)
	return out, nil
}

// dominant names the state the device spent the most time in, which is the
// one-line answer a reader wants before the numbers.
func dominant(w gpuwork.Window) string {
	// A slice, not a map: map order is random, and on a tie the answer has to
	// be the same every run. The first state listed wins a tie.
	states := []struct {
		name string
		d    time.Duration
	}{
		{"allocated-idle", w.AllocatedIdle},
		{"compute-bound", w.ComputeBound},
		{"memory-bound", w.MemoryBound},
		{"busy-other", w.BusyOther},
		{"idle", w.Idle},
	}
	best, bestDur := "none", time.Duration(-1)
	for _, s := range states {
		if s.d > bestDur {
			best, bestDur = s.name, s.d
		}
	}
	return best
}
