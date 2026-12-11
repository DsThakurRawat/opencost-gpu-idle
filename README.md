# opencost-gpu-idle

Work towards [opencost/opencost#4260](https://github.com/opencost/opencost/issues/4260), GPU busy and idle detection.

OpenCost has one number for how busy a GPU is, and that number cannot tell a working GPU from a paid-for one that is doing nothing. This repository holds a classifier that reads the other DCGM fields dcgm-exporter already exports and decides what each GPU was doing, per device, in seconds.

## The problem

OpenCost bills GPUs by reservation. If a pod asks for four GPUs it pays for four GPU-hours, whether or not those GPUs do anything. The only signal OpenCost has about whether they did anything is one DCGM metric, the graphics engine active ratio, which it reports as `gpuEfficiency`. That metric answers "was the engine running".

For LLM serving it sits above 90% whenever there is a single request in flight, because a serving engine keeps its batch non-empty and its memory allocated. [Issue #3915](https://github.com/opencost/opencost/issues/3915) measured what that costs you: hosts reading 93 to 97 percent busy while real capacity use was between 1.7 and 43 percent. The number is not wrong. It is answering a different question from the one cost needs.

## Why a classifier and not a better formula

Because the information is not in that series. A ratio that sits at 0.95 for any non-empty batch cannot be rescaled back into load: nothing downstream can recover what the metric never carried. What separates an idle GPU from a busy one, and a busy one from a productive one, is in other fields dcgm-exporter already exports and OpenCost does not collect. Tensor pipe activity, DRAM activity and board power are in its default counters file, and framebuffer use is there too. Power is the clearest of them, because an allocated GPU with no work sits at its idle power draw whatever its memory still holds.

## What it does

For each sample of each device, three questions.

1. **Was the GPU working?** Yes if tensor, DRAM or SM activity is at or above 5%, or if board power is more than 15% above the measured idle floor. The power check stays off until a floor is supplied, so a missing measurement is never read as work.
2. **If it was working, what was slowing it down?** Tensor pipe busiest is compute-bound (prefill, training). DRAM busiest is memory-bound (decode, which is normal for a model generating tokens). SM activity alone is not a bottleneck: it rises with occupancy whatever the pipes do.
3. **If it was not working, who is paying for it?** A device no container holds is idle. A device a container holds is allocated-idle, and that is the state where the bill keeps running and nothing comes out.

The package works per device and reports a window in seconds, so a pod with eight GPUs no longer hides seven idle ones behind an average.

## Run it

```
git clone https://github.com/DsThakurRawat/opencost-gpu-idle
cd opencost-gpu-idle
go test ./...
go run ./cmd/replay -idle-power 12 testdata
```

Output from the fixtures in this repository:

```
DEVICE                      SAMPLES  WINDOW  GR MEAN  WORK   ALLOC-IDLE  COMPUTE SHARE  GR SATURATED  DOMINANT
GPU-fixture-allocated-idle  60       1m0s    0.005    0.000  1.000       0.000          0.000         allocated-idle
GPU-fixture-decode          60       1m0s    0.971    1.000  0.000       0.000          1.000         memory-bound
GPU-fixture-drain           60       1m0s    0.488    0.500  0.500       0.000          0.500         allocated-idle
GPU-fixture-idle            60       1m0s    0.005    0.000  0.000       0.000          0.000         idle
GPU-fixture-noisy           60       1m0s    0.857    0.883  0.117       0.000          0.883         memory-bound
GPU-fixture-prefill         60       1m0s    0.980    1.000  0.000       1.000          0.000         compute-bound
```

The decode row is the whole problem in one line: 0.971 on the number OpenCost reports today, no compute-bound time in the window, and every sample flagged as engine-saturated with an idle tensor pipe. The drain row is the money case: half the window allocated and doing nothing.

## What is in here

- `gpuwork.go`: the three rules, the window totals, and a CSV reader. Standard library only, no DCGM metric name anywhere, so the dcgm-exporter 4.9.0 rename in [opencost#4282](https://github.com/opencost/opencost/pull/4282) does not touch it.
- `gpuwork_test.go`: a test per rule, a test per fixture, and two that carry the argument (the saturated decode window, and one working device beside seven idle ones disappearing into a pod average).
- `testdata/`: six series of 60 samples. Idle, allocated-idle, decode, prefill, drain, noisy. Each file's header states the situation and the expected classification.
- `cmd/replay/`: reads fixtures and prints one row per device.

## Limitations, plainly

- **The fixtures are synthetic.** They encode a documented physical story per row so the rules can be tested without a GPU. They show the rules do what they claim. They are not evidence that the thresholds are right.
- **The thresholds are placeholders** until real DCGM measurements exist. The procedure to replace them is in the package comment: hold a device idle for a known period, run a light and a heavy workload, place the thresholds between the quiet end and the light workload, then check the error on a window you did not use to choose them.
- **It does not price anything.** It gives seconds. Turning seconds into money is the allocation code, and [opencost#4118](https://github.com/opencost/opencost/issues/4118) already has a design for that.
- **Shared GPUs and MIG are not handled.** When several pods share one device, the exporter reports the same device numbers for each pod, so per-pod attribution double counts. This package works per device, so it does not get that wrong, but it does not solve it either.
- **No measurement has been taken on real hardware yet.** That is the first thing the mentorship work would do, on the project's own cluster.

## Licence

Apache-2.0.
