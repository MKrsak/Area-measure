# Accuracy benchmark

Measures how far the app's area is from the true area, on

* **real photos** (`photos/`, ground truth in `cases-real.json`): objects of
  exactly known size photographed next to a ruler, and
* **synthetic photos** rendered by `synth.py` with a pinhole camera model, so
  that every error source (tilt, object thickness, shadow, blur, low contrast …)
  can be switched on alone and the true area is exact. `t01`–`t04` are flat-lay
  t-shirts (chest 50–52 cm, length 70–72 cm, fabric texture, wrinkles, seams,
  rolled edges) shot from ~1 m: no real t-shirt photo with a known area exists
  (size charts give chest width and length, not the silhouette area), so the
  outline polygon's exact area is the truth. `t05`–`t08` and `s17` add a second
  ruler in the opposite corner and tilt the phone more and more (`[2 rulers]`
  in the output when the app used both).

```sh
pip install opencv-python-headless numpy pillow
python3 bench/synth.py                    # → bench/synth/*.jpg + cases-synth.json
node bench/run.js                         # real + synthetic, needs playwright
node bench/run.js --only lire             # one photo
node bench/shot.js photo.jpg out.png      # what the app sees (canvas screenshot)
```

Columns: `auto` = result without touching anything, `box` = after drawing a box
around the object, `scale` = ruler scale vs. the scale measured by hand,
`seg` = outline alone (app's outline at the true scale vs. truth, synthetic only).

## Photo credits (Wikimedia Commons, resized to 1920 px)

| file | source | author | license |
|---|---|---|---|
| lire-note.jpg | [2000 Lire note with ruler](https://commons.wikimedia.org/wiki/File:2000_Lire_note_with_ruler.jpg) | Mafrmt00 | CC BY-SA 4.0 |
| euro-cents.jpg | [Housemouse droppings with 10 and 20 euro cent coins and a ruler](https://commons.wikimedia.org/wiki/File:Housemouse_(Mus_musculus)_droppings_with_10_and_20_euro_cent_coins_and_a_ruler,_Utrecht,_The_Netherlands,_December_14,_2019.jpg) | Hansmuller | CC BY-SA 4.0 |
| sd-sizes.jpg | [Secure Digital Sizes](https://commons.wikimedia.org/wiki/File:Secure_Digital_Sizes.JPG) | Victorrocha | CC BY 2.5 |
| batteries.jpg | [Batteries comparison … matchstick](https://commons.wikimedia.org/wiki/File:Batteries_comparison_4,5_D_C_AA_AAA_AAAA_A23_9V_CR2032_LR44_matchstick-1.jpeg) | Lead holder | CC BY-SA 3.0 |
