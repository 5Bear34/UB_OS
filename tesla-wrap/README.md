# Black + white wraps: Tesla Model 3 (2017-2023)

- `Wraps/Sketch_Inverted.png`: current design (shown below). Tesla's own "Sketch" example wrap,
  inverted: black body with smooth white edge lines and sketch streaks. Window frames are black with a thin white edge; grille and front fog areas are black
- `Wraps/Black_White_Cartoon.png`: cartoon paint splats
- `Wraps/Black_White_Splatter.png`: finer, more realistic splatter

![Preview](preview.png)

The preview is an approximate mock-up; the car's own Paint Shop view may differ slightly.

## Put it on the car

**Phone:** save `Wraps/Sketch_Inverted.png`, then in the Tesla app (4.59.0+) go to
Creations > Wrap > Upload.

**USB:** format a drive as exFAT or FAT32 and copy the `Wraps` folder to its top level.

Then in the car: Toybox > Paint Shop > Wraps.

This changes the car's on-screen 3D model, not its physical paint. It does not fit the 2024+ Model 3.

## Rebuild

The scripts need numpy, scipy, opencv-python, and `template.png` and `example/Sketch.png` from `model3/` in
[teslamotors/custom-wraps](https://github.com/teslamotors/custom-wraps):

    python3 invert_wrap.py Sketch.png template.png Wraps/Sketch_Inverted.png
    python3 make_wrap.py template.png Wraps/Black_White_Cartoon.png

The preview is drawn over Tesla's vehicle image from that same repository.
