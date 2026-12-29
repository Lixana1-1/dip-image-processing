import numpy as np


def clip8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def to_gray(img):
    img = img.astype(np.float64)
    if img.ndim == 2:
        return img
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _normalize(x):
    lo = x.min()
    hi = x.max()
    if hi - lo < 1e-9:
        return np.zeros(x.shape, dtype=np.uint8)
    return clip8((x - lo) * 255.0 / (hi - lo))


def convert_to_gray(img):
    return clip8(to_gray(img))


def binary_threshold(img, t=128):
    g = to_gray(img)
    rows, cols = g.shape
    out = np.zeros((rows, cols), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            if g[i, j] >= t:
                out[i, j] = 255
            else:
                out[i, j] = 0
    return out


def adjust_brightness(img, bias=40):
    return clip8(img.astype(np.float64) + bias)


def contrast_stretch(img):
    x = img.astype(np.float64)
    lo = np.percentile(x, 1)
    hi = np.percentile(x, 99)
    if hi - lo < 1e-9:
        return img.copy()
    return clip8((x - lo) * 255.0 / (hi - lo))


def histogram_equalization(img):
    g = clip8(to_gray(img))
    rows, cols = g.shape
    hist = np.zeros(256, dtype=np.int64)
    for i in range(rows):
        for j in range(cols):
            hist[g[i, j]] += 1
    cdf = np.cumsum(hist)
    cdf_min = 0
    for v in range(256):
        if hist[v] > 0:
            cdf_min = cdf[v]
            break
    total = rows * cols
    if total == cdf_min:
        return g
    out = np.zeros((rows, cols), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            v = g[i, j]
            out[i, j] = round((cdf[v] - cdf_min) * 255.0 / (total - cdf_min))
    return out


def gamma_correction(img, gamma=0.5):
    x = img.astype(np.float64) / 255.0
    return clip8(255.0 * np.power(x, gamma))


def convolve(img, kernel):
    k = np.array(kernel, dtype=np.float64)
    kh, kw = k.shape
    ph = kh // 2
    pw = kw // 2
    src = img.astype(np.float64)
    rows, cols = src.shape[0], src.shape[1]
    if src.ndim == 3:
        padded = np.pad(src, ((ph, ph), (pw, pw), (0, 0)), mode="edge")
        out = np.zeros_like(src)
        for i in range(kh):
            for j in range(kw):
                out += k[i, j] * padded[i:i + rows, j:j + cols, :]
        return out
    padded = np.pad(src, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros_like(src)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * padded[i:i + rows, j:j + cols]
    return out


def average_filter(img, size=3):
    k = np.ones((size, size), dtype=np.float64) / float(size * size)
    return clip8(convolve(img, k))


def gaussian_kernel(size=5):
    sigma = size / 5.0
    c = size // 2
    k = np.zeros((size, size), dtype=np.float64)
    total = 0.0
    for i in range(size):
        for j in range(size):
            x = i - c
            y = j - c
            v = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
            k[i, j] = v
            total += v
    return k / total


def gaussian_filter(img, size=5):
    return clip8(convolve(img, gaussian_kernel(size)))


def median_filter(img, size=3):
    r = size // 2
    src = img.astype(np.float64)
    rows, cols = src.shape[0], src.shape[1]
    if src.ndim == 3:
        padded = np.pad(src, ((r, r), (r, r), (0, 0)), mode="edge")
        stack = []
        for i in range(size):
            for j in range(size):
                stack.append(padded[i:i + rows, j:j + cols, :])
        return clip8(np.median(np.stack(stack, axis=0), axis=0))
    padded = np.pad(src, ((r, r), (r, r)), mode="edge")
    stack = []
    for i in range(size):
        for j in range(size):
            stack.append(padded[i:i + rows, j:j + cols])
    return clip8(np.median(np.stack(stack, axis=0), axis=0))


def add_salt_pepper(img, amount=0.05):
    out = img.copy()
    rows, cols = out.shape[0], out.shape[1]
    total = rows * cols
    count = int(total * amount)
    noise = np.random.randint(0, total, count * 2)
    for n in range(count):
        i = noise[n] // cols
        j = noise[n] % cols
        if out.ndim == 3:
            out[i, j, :] = 0
        else:
            out[i, j] = 0
    for n in range(count, count * 2):
        i = noise[n] // cols
        j = noise[n] % cols
        if out.ndim == 3:
            out[i, j, :] = 255
        else:
            out[i, j] = 255
    return out


def sobel_edges(img):
    g = to_gray(img)
    kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    ky = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    gx = convolve(g, kx)
    gy = convolve(g, ky)
    return clip8(np.sqrt(gx * gx + gy * gy))


def laplacian_edges(img):
    g = to_gray(img)
    k = [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
    lap = convolve(g, k)
    return clip8(np.abs(lap))


def _distance_grid(shape):
    rows, cols = shape
    i = np.arange(rows).reshape(rows, 1)
    j = np.arange(cols).reshape(1, cols)
    cr = rows // 2
    cc = cols // 2
    return np.sqrt((i - cr) ** 2 + (j - cc) ** 2)


def _lowpass_mask(d, cutoff, kind, order=2):
    if kind == "ideal":
        return (d <= cutoff).astype(np.float64)
    if kind == "gaussian":
        return np.exp(-(d * d) / (2.0 * cutoff * cutoff))
    return 1.0 / (1.0 + (d / cutoff) ** (2 * order))


def _fft_filter(img, cutoff, kind, high):
    g = to_gray(img)
    rows, cols = g.shape
    f = np.fft.fftshift(np.fft.fft2(g))
    d = _distance_grid((rows, cols))
    low = _lowpass_mask(d, cutoff, kind)
    mask = 1.0 - low if high else low
    out = np.fft.ifft2(np.fft.ifftshift(f * mask))
    return np.real(out)


def ideal_lowpass(img, cutoff=30):
    return clip8(_fft_filter(img, cutoff, "ideal", False))


def gaussian_lowpass(img, cutoff=30):
    return clip8(_fft_filter(img, cutoff, "gaussian", False))


def butterworth_lowpass(img, cutoff=30):
    return clip8(_fft_filter(img, cutoff, "butterworth", False))


def ideal_highpass(img, cutoff=30):
    return _normalize(_fft_filter(img, cutoff, "ideal", True))


def gaussian_highpass(img, cutoff=30):
    return _normalize(_fft_filter(img, cutoff, "gaussian", True))


def butterworth_sharpen(img, cutoff=30):
    if img.ndim == 3:
        out = np.zeros(img.shape, dtype=np.float64)
        for c in range(img.shape[2]):
            ch = img[:, :, c].astype(np.float64)
            out[:, :, c] = ch + _fft_filter(ch, cutoff, "butterworth", True)
        return clip8(out)
    g = img.astype(np.float64)
    return clip8(g + _fft_filter(g, cutoff, "butterworth", True))


def dilate_mask(mask, size=3):
    r = size // 2
    rows, cols = mask.shape
    padded = np.pad(mask.astype(np.uint8), r, mode="constant", constant_values=0)
    out = np.zeros((rows, cols), dtype=bool)
    for i in range(size):
        for j in range(size):
            out |= padded[i:i + rows, j:j + cols].astype(bool)
    return out


def _flood_from_border(free):
    rows, cols = free.shape
    reach = np.zeros((rows, cols), dtype=bool)
    stack = []
    for i in range(rows):
        if free[i, 0]:
            stack.append((i, 0))
        if free[i, cols - 1]:
            stack.append((i, cols - 1))
    for j in range(cols):
        if free[0, j]:
            stack.append((0, j))
        if free[rows - 1, j]:
            stack.append((rows - 1, j))
    while stack:
        i, j = stack.pop()
        if reach[i, j] or not free[i, j]:
            continue
        reach[i, j] = True
        if i > 0:
            stack.append((i - 1, j))
        if i < rows - 1:
            stack.append((i + 1, j))
        if j > 0:
            stack.append((i, j - 1))
        if j < cols - 1:
            stack.append((i, j + 1))
    return reach


def edge_segmentation(img, t=60, size=3):
    g = to_gray(img)
    kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    ky = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    gx = convolve(g, kx)
    gy = convolve(g, ky)
    mag = np.sqrt(gx * gx + gy * gy)
    edges = dilate_mask(mag > t, size)
    outside = _flood_from_border(~edges)
    objects = ~outside
    return objects.astype(np.uint8) * 255


def _kmeans(points, k, iters=8):
    idx = np.linspace(0, points.shape[0] - 1, k).astype(int)
    centers = points[idx].copy()
    labels = np.zeros(points.shape[0], dtype=int)
    for _ in range(iters):
        d = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        for c in range(k):
            sel = labels == c
            if np.any(sel):
                centers[c] = points[sel].mean(axis=0)
    return centers, labels


def knn_segmentation(img, segments=4, k=3):
    rgb = img.astype(np.float64)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=2)
    rows, cols = rgb.shape[0], rgb.shape[1]

    step = max(1, int(round(np.sqrt(rows * cols / 400.0))))
    train = []
    for i in range(0, rows, step):
        for j in range(0, cols, step):
            train.append(rgb[i, j])
    train = np.array(train)
    if train.shape[0] < segments:
        return clip8(rgb)

    centers, train_labels = _kmeans(train, segments)

    out = np.zeros((rows, cols, 3), dtype=np.float64)
    block_rows = max(1, 8000 // cols)
    for r0 in range(0, rows, block_rows):
        block = rgb[r0:r0 + block_rows].reshape(-1, 3)
        d = ((block[:, None, :] - train[None, :, :]) ** 2).sum(axis=2)
        nn = np.argpartition(d, k - 1, axis=1)[:, :k]
        nn_labels = train_labels[nn]
        counts = np.zeros((block.shape[0], segments), dtype=np.int32)
        for c in range(segments):
            counts[:, c] = (nn_labels == c).sum(axis=1)
        labels = counts.argmax(axis=1)
        out[r0:r0 + block_rows] = centers[labels].reshape(-1, cols, 3)
    return clip8(out)
