# Image Processing Web Application

A small web application for the Digital Image Processing course. The user uploads a
JPG or PNG image, chooses the result he needs from a list, clicks **Apply**, and sees
the original image and the result side by side. The result can be downloaded as PNG.

All the filters are written by hand with NumPy and loops. No ready-made filter from
OpenCV or SciPy is used (no `cv2.medianBlur`, no `cv2.Sobel`, no `scipy.ndimage`).

## Requirements

- Python 3.9 or newer
- Flask, NumPy, Pillow (installed from `requirements.txt`)

## How to install and run

1. Open a terminal in the project folder.

2. Create a virtual environment:

   Windows:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```

   macOS / Linux:
   ```
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the packages:

   ```
   pip install -r requirements.txt
   ```

4. Start the application:

   ```
   python app.py
   ```

5. Open this address in the browser:

   ```
   http://127.0.0.1:5000
   ```

6. To stop the server, press `Ctrl + C` in the terminal.

If port 5000 is already used (macOS uses it for AirPlay Receiver), open `app.py`
and change the last line to another port, for example `app.run(debug=True, port=5001)`.

## How to use

1. Choose a JPG or PNG image and press **Upload**, or press **Use the sample sky
   photo** to open the photo that ships with the project.
2. The page shows the **Original** on the left and the **Result** on the right.
3. Choose the goal from the dropdown list, change the sliders if needed, and press **Apply**.
4. The result replaces the right image, and the line under the images shows what has been applied.
5. Press **Download result** to save the result as `result.png`.
6. **Add salt & pepper** puts noise on the image so the noise removal filters can be tested.
7. **Back to original** throws away everything that was applied.

Every **Apply** works on the current result, so more than one filter can be applied
one after the other (for example: add noise, then median filter, then edge detection).

## Goals and the algorithm behind each one

| Goal in the list | Algorithm | Function |
| --- | --- | --- |
| Convert to grayscale | RGB to Gray: 0.299R + 0.587G + 0.114B | `convert_to_gray` |
| Black & white (binary) | Thresholding, T = 128 (slider) | `binary_threshold` |
| Brighter / darker | Add a bias, then clip to 0-255 | `adjust_brightness` |
| Improve contrast | Contrast stretching (1% - 99%) | `contrast_stretch` |
| Improve contrast | Histogram equalization | `histogram_equalization` |
| Fix dark / bright image | Gamma correction | `gamma_correction` |
| Remove noise | Median filter | `median_filter` |
| Remove noise / Blur | Average filter | `average_filter` |
| Blur / smooth | Gaussian filter | `gaussian_filter` |
| Blur / smooth | Butterworth low pass (FFT) | `butterworth_lowpass` |
| Detect edges | Sobel (gradient magnitude) | `sobel_edges` |
| Detect edges | Laplacian | `laplacian_edges` |
| Sharpen | Butterworth high pass sharpening | `butterworth_sharpen` |
| Frequency filters | Ideal low pass / high pass | `ideal_lowpass`, `ideal_highpass` |
| Frequency filters | Gaussian low pass / high pass (FFT) | `gaussian_lowpass`, `gaussian_highpass` |
| Separate objects | Edge segmentation + hole filling | `edge_segmentation` |
| Separate objects | KNN color segmentation | `knn_segmentation` |

## Short explanation of the important functions

- `contrast_stretch(img)` takes the 1% and 99% brightness of the image as the new
  black and white points and stretches everything between them to the full 0-255
  range, so the result does not depend on one very dark or very bright pixel.

- `to_gray(img)` converts an RGB image to grayscale with the luminance formula.
  If the image is already grayscale it is returned as it is, so every filter works
  on both RGB and grayscale input.

- `convolve(img, kernel)` is the correlation/convolution used by the spatial filters.
  The image is padded with the edge pixels, then the kernel is moved over it and the
  weighted sum is written in the output. The loops are over the kernel coefficients,
  and NumPy does the addition over the whole image at once.

- `median_filter(img, size)` takes the median of the `size x size` window around every
  pixel. This removes salt and pepper noise and keeps the edges.

- `_fft_filter(img, cutoff, kind, high)` moves the image to the frequency domain with
  `np.fft.fft2`, shifts the zero frequency to the center, multiplies by a mask, then
  returns to the spatial domain with `np.fft.ifft2`. The mask is built by hand:
  ideal (1 inside the circle, 0 outside), Gaussian, or Butterworth.

- `butterworth_sharpen(img, cutoff)` adds the Butterworth high pass result to the
  original image, so the edges become stronger.

- `edge_segmentation(img, t, size)` finds the edges with Sobel, thickens them with a
  dilation, then floods the background from the border of the image. Every region that
  the flood cannot reach is inside an object, so the holes are filled.

- `knn_segmentation(img, segments, k)` takes a sample of the pixels, groups the sample
  into `segments` color groups with k-means, then classifies every pixel with a k-NN
  vote (k = 3) between the labelled samples. Each pixel takes the mean color of the
  group that won.

## Notes

- Uploaded images are resized so the longest side is at most 1200 px. The filters are
  written with plain NumPy, so this keeps the page fast.
- The frequency filters work on the grayscale version of the image, because the FFT is
  applied to one channel.
- Images are stored in `static/uploads/` while the app is running. They are temporary
  files and can be deleted at any time.

## The sample image

`sample.jpg` is a photo of a blue sky with cumulus clouds by **Babak Farrokhi**,
from Wikimedia Commons, licensed under **CC BY 2.0**:

<https://commons.wikimedia.org/wiki/File:Blue_sky_with_fluffy_clouds_(4598311778).jpg>

The photo is used unchanged apart from a small crop at the bottom and a resize
to 1600 px wide.

## Project structure

```
dip_project/
  app.py               Flask routes: upload, apply, noise, reset, download
  filters.py           all the image processing functions
  requirements.txt     Flask, NumPy, Pillow
  README.md            this file
  sample.jpg           the sample sky photo (credit above)
  templates/
    index.html         the page
  static/
    style.css          the styles
    favicon.svg        the small icon in the browser tab
    uploads/           uploaded images (created automatically)
```
