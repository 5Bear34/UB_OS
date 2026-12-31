# Black + white splatter wrap: Tesla Model 3 (2017-2023)

Black body, white pinstripe along every panel edge, clean cartoon paint splats streaking from nose to tail.

- `Wraps/Black_White_Cartoon.png`: current design (shown below)
- `Wraps/Black_White_Splatter.png`: first version, with finer, more realistic splatter

![Preview](preview.png)

The preview is an approximate mock-up; the car's own Paint Shop view may differ slightly.

## Put it on the car

**Phone:** save `Wraps/Black_White_Cartoon.png`, then in the Tesla app (4.59.0+) go to
Creations > Wrap > Upload.

**USB:** format a drive as exFAT or FAT32 and copy the `Wraps` folder to its top level.

Then in the car: Toybox > Paint Shop > Wraps.

This changes the car's on-screen 3D model, not its physical paint. It does not fit the 2024+ Model 3.

## Rebuild

`make_wrap.py` needs numpy, scipy, opencv-python, and `model3/template.png` from
[teslamotors/custom-wraps](https://github.com/teslamotors/custom-wraps):

    python3 make_wrap.py template.png Wraps/Black_White_Cartoon.png

The preview is drawn over Tesla's vehicle image from that same repository.
