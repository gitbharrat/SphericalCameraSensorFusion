# SphericalCameraSensorFusion

Projecting LiDAR into a 360° camera image and creating a colorized 3D point
cloud.

```text
LiDAR XYZ + 360° RGB + camera_from_lidar
                    ↓
          Spherical projection
                    ↓
          Equirectangular UV
                    ↓
          Bilinear RGB sampling
                    ↓
            XYZRGB point cloud
```

![Colorized LiDAR point cloud](docs/viewer.jpg)

*The result: LiDAR geometry wearing the 360° camera's appearance. The storefront
poster, the shop windows, and the paving are all camera pixels attached to
LiDAR points. The dark ellipse is the sensor's own blind spot.*

This is a focused geometry project. It does not include SLAM, ROS, mapping,
training, camera capture, or LiDAR drivers. It runs from a small automatically
downloaded subset of the public
[HELVIPAD dataset](https://huggingface.co/datasets/chcorbi/helvipad).

## Example: input and output

**Input 1 — 360° equirectangular panorama** (1920×512, from the bottom camera):

![Input panorama](docs/input_panorama.jpg)

**Input 2 — LiDAR sweep** (54,089 points, XYZ only, colored here by range):

![Raw LiDAR](docs/raw_lidar.jpg)

**Input 3 — calibration**, a rigid `camera_from_lidar` transform:

```text
rotation_matrix     [[-0.6909925, -0.72270667,  0.01498109],
                     [-0.72284182,  0.69097946, -0.00686258],
                     [-0.00539199, -0.01557095, -0.99986423]]
translation_vector  [-0.03802397, 0.08226041, -0.38949371]
```

**Output 1 — LiDAR projected onto the panorama**, colored by range. Points land
on the surfaces that produced them, which is what makes the fusion trustworthy:

![LiDAR overlay](docs/lidar_overlay.jpg)

**Output 2 — the colorized XYZRGB cloud**, written as `rgb_cloud.ply` and
rendered here by the built-in static preview:

![Colorized point cloud](docs/rgb_cloud.jpg)

Every point keeps its metric LiDAR position; only the color comes from the
camera. The interactive version is `viewer.html` — see
[Interactive viewer](#interactive-viewer).

## Sensor fusion problem

LiDAR measures metric 3D geometry. A camera measures appearance. The two
sensors use different coordinate frames, so a point must first be transformed
from the LiDAR frame into the camera frame:

```text
point_camera = camera_from_lidar @ point_lidar
```

The transformed direction is mapped to the panorama. The floating-point image
coordinate is sampled, and the resulting RGB value is attached to the original
LiDAR point. The camera does not change the geometry.

## Dataset

[HELVIPAD](https://github.com/vita-epfl/Helvipad) contains equirectangular
images, original LiDAR PCD files, and camera–LiDAR calibration. The bootstrapper
reads the official split metadata, derives matching LiDAR paths from shared
recording/frame IDs, downloads ten pairs by default, validates both formats,
and writes a local manifest.

The upstream `calibration.json` currently misses two commas. The bootstrapper
repairs only those two known separators and stores normalized valid JSON. Other
JSON corruption still fails visibly.

```bash
python tools/bootstrap_data.py
```

The local subset is intentionally small:

```text
data/helvipad/
├── calibration.json
├── manifest.json
├── frame_000/
│   ├── image.png
│   ├── lidar.pcd
│   └── reference_depth.png
└── ...
```

`reference_depth.png` is HELVIPAD's own published depth map for the frame. It is
never used by the fusion pipeline; it exists only so the projection can be
checked against an independent source. See [Verification](#verification).

Use another split, camera, recording, or subset size when needed:

```bash
python tools/bootstrap_data.py --split test --camera bottom --count 5
```

## Coordinate frames

Camera optical coordinates are explicit throughout the code:

```text
+x right
+y down
+z forward
```

The calibration loader forms a homogeneous 4×4 transform from HELVIPAD's
rotation matrix and translation vector. HELVIPAD's native calibration axes are
then converted to the documented optical convention with
`optical_xyz = [-native_y, -native_z, native_x]`. `back_lens` is used by
default because it matches the released bottom panorama/depth projection;
`--lens front_lens` keeps the other published extrinsic available.

## Equirectangular projection

For camera point `(x, y, z)`:

```text
longitude = atan2(x, z)
latitude  = atan2(-y, sqrt(x² + z²))

u = width  × (longitude / 2π + 0.5)
v = height × (0.5 - latitude / π)
```

Horizontal coordinates wrap with `u % width`. Vertical coordinates never wrap.
Points outside the vertical image bounds, points at zero range, and non-finite
points are invalid.

HELVIPAD stores a 1920×512 vertical crop from a 1920×960 full equirectangular
panorama. Its crop begins at full-panorama row 192, placing the horizon at image
row 288. Projection first uses the full height and then subtracts the crop
offset. Using 512 directly as the spherical height incorrectly squeezes every
vertical angle and is covered by regression tests.

## RGB sampling

OpenCV loads BGR, so the dataset boundary explicitly converts each image to
RGB. Projected floating-point pixels are sampled with bilinear interpolation.
The sampler also interpolates across the left/right panorama seam; it rejects
vertical wrapping.

## Verification

Eyeballing an overlay proves very little: a projection can look plausible and
still be wrong by degrees. HELVIPAD also publishes, for every frame, a sparse
depth map built by projecting the same LiDAR sweep into the same image. That
makes it an independent answer key for this project's geometry.

```bash
python experiments/04_validate_projection.py --frame 0
```

```text
Projection vs HELVIPAD reference depth (frame 0)
  projected points          54089
  reference depth pixels    53670
  matched within 1 px       71.3%
  landed on exact pixel     74.9%
  median depth error        0.0026 m
  pixel bias                u -0.089  v -0.032
  PASS
```

The check reports three independent things:

- **Median depth error** — 2.6 mm, which is the 1/256 m quantisation of the
  published PNG. The transform and the range calculation agree with HELVIPAD.
- **Pixel bias** — the mean signed offset between each projected point and the
  reference pixel it matches. A wrong axis convention, a half-pixel error, or a
  mistaken crop offset all show up here as a systematic shift. It is under a
  tenth of a pixel, so no such error is present.
- **Match rate** — how many points land on a reference pixel at all. The
  remainder are points HELVIPAD's own rasteriser dropped when two returns fell
  in one pixel.

This also settles two choices empirically. `back_lens` matches 71% of points
against the reference where `front_lens` matches 42%, and the 192-row crop
offset is confirmed because any other value would appear as vertical bias. The
command exits non-zero when a threshold is missed, so it works in CI.

## Outputs

Running the complete pipeline creates:

```text
artifacts/frame_000/
├── image.png
├── raw_lidar.png
├── lidar_overlay.png
├── rgb_cloud.png
├── rgb_cloud.ply
└── viewer.html
```

The PNG point-cloud views use a dependency-light static renderer. The PLY file
contains binary little-endian `x y z red green blue` vertices and opens in tools
such as Open3D, CloudCompare, or MeshLab.

`artifacts/` and `data/` are not tracked in git, because both are reproducible
from `bootstrap_data.py` and the pipeline. The images shown in this README live
in `docs/` and are downscaled copies of exactly these outputs.

### Interactive viewer

`viewer.html` is a self-contained WebGL page: the point cloud is embedded in it,
so it opens in any browser with no server, no install, and no network access.

```bash
python experiments/05_viewer.py --frame 0
```

It orbits, zooms, and pans, and it toggles between camera RGB and range colour —
which is the raw-LiDAR and fused-RGB comparison in a single view. The point-size
and maximum-range sliders keep distant returns from crowding the scene.

The overlay keeps the image readable by displaying at most 15,000 evenly spaced
LiDAR points as one-pixel markers. This is display-only sampling: projection,
RGB fusion, and PLY export continue to use every valid LiDAR point.

## Correct vs. wrong calibration

The ablation adds 5° of yaw and 10 cm of camera-frame x translation. It places
the correct and incorrect LiDAR overlays side by side:

```bash
python experiments/02_extrinsic_ablation.py
```

![Correct vs wrong extrinsic](docs/extrinsic_ablation.jpg)

Five degrees is a small number on paper. In the right-hand panel the LiDAR
returns slide off the pillars and shopfront they came from, and any color
sampled at those pixels would be attached to the wrong geometry. This is why
the projection is checked against reference depth rather than trusted by eye.

Output: `artifacts/extrinsic_ablation.png`.

## Installation

Python 3.11 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

The interactive viewer needs nothing beyond this: it renders in the browser.
Open3D remains optional, and is only used by `viewer --open3d`. It does not
publish wheels for every new Python release — there is no Python 3.13 wheel at
the time of writing — so install it only on a supported version:

```bash
python -m pip install -e '.[viewer]'
```

## Run

```bash
python tools/bootstrap_data.py
python app.py
```

Individual experiments are also executable:

```bash
python experiments/01_projection.py
python experiments/02_extrinsic_ablation.py
python experiments/03_rgb_pointcloud.py
python experiments/04_validate_projection.py
python experiments/05_viewer.py
```

Pass `--frame 4` to process a different manifest entry. The viewer command
writes `viewer.html` and opens it in the default browser; `--no-open` only
writes it, and `--open3d` additionally opens the native Open3D window when that
optional extra is installed.

## Quality checks

```bash
python -m pytest
python -m flake8 src tools experiments tests app.py
python -m pylint src tools experiments tests app.py
```

## Limitations

- A projected point is not guaranteed to be visible. A range/occlusion buffer
  is intentionally left as the first follow-up improvement. This is the largest
  remaining source of wrong colours: a wall behind a person can still be given
  the person's colour.
- HELVIPAD publishes front/back lens extrinsics for a stitched panorama. The
  CLI makes that choice explicit, but this project does not recalibrate them.
- Verification covers the `bottom` camera, because that is the camera the
  published depth maps describe. A `--camera top` subset still fuses, but
  `validate` refuses rather than silently comparing against the wrong image.
- There is no temporal aggregation or LiDAR deskew.
- Static point-cloud previews are for inspection, not metric rendering.

## Project layout

```text
src/spherical_camera_sensor_fusion/
├── camera/          # equirectangular project/unproject
├── datasets/        # manifest, calibration, and PCD loading
├── fusion/          # sampling and color attachment
├── geometry/        # spherical math and rigid transforms
├── validation/      # agreement with published depth maps
└── visualization/   # overlays, PLY, previews, and the WebGL viewer
```

The HELVIPAD paper is available from
[CVPR 2025 Open Access](https://openaccess.thecvf.com/content/CVPR2025/html/Zayene_HELVIPAD_A_Real-World_Dataset_for_Omnidirectional_Stereo_Depth_Estimation_CVPR_2025_paper.html).
