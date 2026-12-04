# Area Measure

Simple web app: take a photo of an object lying next to a ruler and it calculates the object's area.

**How it works**
1. Take a photo with the **level camera** (live preview with a spirit level from the phone's tilt sensor; the photo is taken automatically once the phone is flat), the phone's camera, or choose an image.
2. The ruler is found on a best-effort basis: a rough search for periodic tick marks (FFT over image tiles) on a reduced image, then a zoom into a full-resolution strip around it where the tick spacing is measured precisely. Tick lengths (longer every 5th/10th tick) tell 1 mm from 5 mm ticks and where the cm marks are; the handles go on cm marks and the length is filled in.
3. If Chrome's built-in AI (Gemini Nano, Prompt API with image input) is available, it names the main object and gives its approximate box (and a rough ruler location). Everything runs locally on your device.
4. The object outline is found with image analysis (background color model + edges + hole filling; the ruler itself is excluded), choosing the shape that matches the AI box or the most central large shape.
   A box you drag around the object is segmented with **GrabCut** (colour models for object and background + a graph cut that follows the object's edges), which also works for light objects on a light background.
5. Area = object pixels ÷ (pixels per cm)².

You can always correct the result: drag the red line roughly onto the ruler (it zooms in there and reads the ticks), drag a handle (it snaps to the nearest tick), or type the length; drag a box around the object or tap it.

**Accuracy** (`bench/`, see its README): real photos of objects with exactly known size and synthetic photos rendered with a camera model.
With a box around the object, flat objects photographed from above come out within ~1 % (median 0.3 % for the outline, ruler scale ≈ 0.0 %).
What remains is physics, not detection: every 1° of camera tilt across the ruler costs ~0.7 % of area, and an object that is thicker than the ruler is high
appears too large (3 cm at 55 cm distance: +11 %) – lay the ruler on top of thick objects.
**Two rulers** (optional): put one ruler along x in one corner and another along y in the opposite corner. The app finds both and interpolates the scale between them, which cancels the tilt error that a single ruler cannot see (tilt across its own direction): a t-shirt shot with the phone 6° off level measures −1 % instead of +11 %. The second ruler can also be placed by hand (➕ 2nd ruler, amber line).
Big flat objects work too: t-shirts photographed from ~1 m (1 mm ticks only ~3 px apart – the app then searches the full-resolution photo) measure within ~1 % when the phone is held level.

**Hosting:** plain static files (`index.html`, `app.js`, `ruler.js`, `grabcut.js`, `camera.js`, `style.css`) – served by GitHub Pages, no build step.
