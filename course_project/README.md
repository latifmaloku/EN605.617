# Active Contour Image Segmentation

This project uses an **active contour**, also known as “snake,” to outline
an object in an image. You place a few starting points near the object, and the
algorithm adjusts the outline to fit the image. It balances following visible
image boundaries with keeping the outline smooth and its points well spaced.

## High-level architecture

1. **Application and inputs (`main.cpp`)** load the image and coordinate the
   run.
2. **Contour selection (`contour_selector.cpp`)** displays the image so you can
   place starting points and adjust contour settings.
3. **Contour processing** is implemented separately for the CPU
   (`snake_CPU.cpp`) and CUDA GPU (`snake_GPU.cu`). In the default GPU-enabled
   mode, both process the same starting contour and settings, and the app
   reports their processing times.
## Build

The project requires a C++17 compiler and OpenCV. The GPU version additionally
requires CUDA.

```bash
# Build the CUDA/GPU executable
./build.sh

# CPU-only executable
make cpu

# CUDA/GPU executable
make gpu
```

The CPU-only executable runs the CPU implementation. The GPU-enabled
`snake_app_gpu` executable can run CPU, GPU, or both; its default mode is both.

## Run

From the `course_project` directory, the default command uses
`./data/Lena.bmp` and runs both implementations when using the GPU executable:

```bash
./run.sh
```

Inputs are optional. Use named options to choose another image or execution
mode:

```bash
./snake_app_gpu --image ./data/another-image.bmp --mode gpu
./snake_app_gpu --mode cpu
./snake_app_gpu --mode both
```

The available modes are `cpu`, `gpu`, and `both`. A CPU-only build supports
`--mode cpu`; if run without `--mode`, it falls back to CPU with a warning
because GPU support is unavailable.

Use `--help` to display the command-line options. The image and execution mode
are optional named inputs; positional image paths and positional `cpu`/`gpu`/
`both` arguments are not accepted.

## Contour settings

The contour settings can be adjusted with the GUI sliders before each run.
Numerical options can also be supplied on the command line:

| Option | What it controls | Default |
| --- | --- | ---: |
| `--alpha <value>` | Keeps contour points evenly spaced. | 0.5 |
| `--beta <value>` | Discourages sharp bends and favors a smoother outline. | 1.82 |
| `--gamma <value>` | Controls how strongly the contour follows image boundaries. | 4.2 |
| `--balloon <value>` | Pushes the contour outward (positive) or inward (negative). | -5 |
| `--window-radius <1-3>` | Maximum local distance a contour point can move per update. | 2 |
| `--iterations <count>` | Maximum number of contour adjustment cycles. | 20,000 |
| `--resample-interval <count>` | How often the contour point spacing is refreshed. | 20 |
| `--resample-spacing <pixels>` | Target spacing between contour points during resampling. | 4.0 |
| `--initial-spacing <pixels>` | Starting distance between contour points. | 1.5 |
| `--gaussian-sigma <value>` | Image-gradient smoothing; larger values reduce sensitivity to small image changes. | 1.0 |
| `--convergence-mean-threshold <pixels>` | Average point movement below which the contour can be considered stable. | 0.026000001 |
| `--convergence-max-threshold <pixels>` | Maximum movement of any one point allowed for stability. | 0.2 |
| `--convergence-stable-checks <count>` | Number of consecutive stable cycles required to stop early. | 3 |

For example:

```bash
./snake_app_gpu --image ./data/Lena.bmp --mode both \
  --alpha 0.5 --beta 1.82 --gamma 4.2 --iterations 500
```

The GUI's **Alpha**, **Beta**, **Gamma**, **Window radius**, **Iterations**,
**Resample interval**, **Initial spacing**, **Mean move**, and **Max move**
sliders adjust the corresponding settings. Balloon remains available as a
command-line option but is not adjustable in the GUI. Periodic resampling is
always enabled.

## Select and review a contour

- **Left-click** the image to add starting points around the object.
- Press **C** to close the outline by joining the last point to the first.
- Click **Run Snake** or press **Enter** to process the selected outline.
- On the result screen, choose **Adjust & Run Again** to tune settings or
  **Use Current** to finish.
- Press **Esc** to cancel/exit, or click a window's **close button** to exit
  the application.
