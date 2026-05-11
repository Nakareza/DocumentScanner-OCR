import cv2
import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
#  FUNGSI-FUNGSI ASLI (dipertahankan tanpa perubahan logika)
# ═══════════════════════════════════════════════════════════════════════════════

def stackImages(imgArray, scale, lables=[]):
    rows = len(imgArray)
    cols = len(imgArray[0])
    rowsAvailable = isinstance(imgArray[0], list)
    width = imgArray[0][0].shape[1]
    height = imgArray[0][0].shape[0]

    if rowsAvailable:
        for x in range(0, rows):
            for y in range(0, cols):
                if imgArray[x][y].shape[:2] == imgArray[0][0].shape[:2]:
                    imgArray[x][y] = cv2.resize(imgArray[x][y], (0, 0), None, scale, scale)
                else:
                    imgArray[x][y] = cv2.resize(imgArray[x][y],
                                                 (imgArray[0][0].shape[1], imgArray[0][0].shape[0]),
                                                 None, scale, scale)
                if len(imgArray[x][y].shape) == 2:
                    imgArray[x][y] = cv2.cvtColor(imgArray[x][y], cv2.COLOR_GRAY2BGR)
        imageBlank = np.zeros((height, width, 3), np.uint8)
        hor = [imageBlank] * rows
        for x in range(0, rows):
            hor[x] = np.hstack(imgArray[x])
        ver = np.vstack(hor)
    else:
        for x in range(0, rows):
            if imgArray[x].shape[:2] == imgArray[0].shape[:2]:
                imgArray[x] = cv2.resize(imgArray[x], (0, 0), None, scale, scale)
            else:
                imgArray[x] = cv2.resize(imgArray[x],
                                         (imgArray[0].shape[1], imgArray[0].shape[0]),
                                         None, scale, scale)
            if len(imgArray[x].shape) == 2:
                imgArray[x] = cv2.cvtColor(imgArray[x], cv2.COLOR_GRAY2BGR)
        hor = np.hstack(imgArray)
        ver = hor

    if len(lables) != 0:
        eachImgWidth = int(ver.shape[1] / cols)
        eachImgHeight = int(ver.shape[0] / rows)
        for d in range(0, rows):
            for c in range(0, cols):
                cv2.rectangle(ver,
                              (c * eachImgWidth, eachImgHeight * d),
                              (c * eachImgWidth + len(lables[d][c]) * 13 + 27, 30 + eachImgHeight * d),
                              (255, 255, 255), cv2.FILLED)
                cv2.putText(ver, lables[d][c],
                            (eachImgWidth * c + 10, eachImgHeight * d + 20),
                            cv2.FONT_HERSHEY_COMPLEX, 0.7, (255, 0, 255), 2)
    return ver


def reorder(myPoints):
    myPoints = myPoints.reshape((4, 2))
    myPointsNew = np.zeros((4, 1, 2), dtype=np.int32)
    add = myPoints.sum(1)
    myPointsNew[0] = myPoints[np.argmin(add)]   # Top-Left     → nilai x+y terkecil
    myPointsNew[3] = myPoints[np.argmax(add)]   # Bottom-Right → nilai x+y terbesar
    diff = np.diff(myPoints, axis=1)
    myPointsNew[1] = myPoints[np.argmin(diff)]  # Top-Right    → nilai x-y terkecil
    myPointsNew[2] = myPoints[np.argmax(diff)]  # Bottom-Left  → nilai x-y terbesar
    return myPointsNew


def biggestContour(contours):
    biggest = np.array([])
    max_area = 0
    for i in contours:
        area = cv2.contourArea(i)
        if area > 5000:
            peri = cv2.arcLength(i, True)
            approx = cv2.approxPolyDP(i, 0.02 * peri, True)
            if area > max_area and len(approx) == 4:
                biggest = approx
                max_area = area
    return biggest, max_area


def drawRectangle(img, biggest, thickness):
    cv2.line(img, (biggest[0][0][0], biggest[0][0][1]),
             (biggest[1][0][0], biggest[1][0][1]), (0, 255, 0), thickness)
    cv2.line(img, (biggest[0][0][0], biggest[0][0][1]),
             (biggest[2][0][0], biggest[2][0][1]), (0, 255, 0), thickness)
    cv2.line(img, (biggest[3][0][0], biggest[3][0][1]),
             (biggest[2][0][0], biggest[2][0][1]), (0, 255, 0), thickness)
    cv2.line(img, (biggest[3][0][0], biggest[3][0][1]),
             (biggest[1][0][0], biggest[1][0][1]), (0, 255, 0), thickness)
    return img


def initializeTrackbars(initialTracbarVals=0):
    # Gunakan WINDOW_NORMAL agar kompatibel di Windows
    cv2.namedWindow("Trackbars", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Trackbars", 360, 240)
    cv2.createTrackbar("Threshold1", "Trackbars", 75, 255, nothing)   # default lebih rendah agar tepi terdeteksi
    cv2.createTrackbar("Threshold2", "Trackbars", 150, 255, nothing)  # Threshold2 harus > Threshold1


def valTrackbars():
    Threshold1 = cv2.getTrackbarPos("Threshold1", "Trackbars")
    Threshold2 = cv2.getTrackbarPos("Threshold2", "Trackbars")
    return Threshold1, Threshold2


def nothing(x):
    pass


# ═══════════════════════════════════════════════════════════════════════════════
#  FUNGSI-FUNGSI BARU — PIPELINE PENINGKATAN KUALITAS SCAN
# ═══════════════════════════════════════════════════════════════════════════════

def applyCLAHE(imgGray, clipLimit=3.0, tileGridSize=(8, 8)):
    """Terapkan CLAHE untuk meningkatkan kontras lokal tanpa menghilangkan detail."""
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    return clahe.apply(imgGray)


def unsharpMask(img, sigma=1.0, strength=1.5):
    """Sharpening menggunakan Unsharp Masking — memperkuat tepi dan detail."""
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return sharpened


def multiScaleCanny(imgBlur, thres1, thres2, sigma=0.33):
    """
    Edge detection multi-skala: gabungkan Canny pada 2 resolusi
    untuk menangkap tepi kuat maupun halus.
    Jika threshold = 0, gunakan Otsu/median sebagai fallback otomatis.
    """
    # Fallback otomatis jika threshold dari trackbar = 0
    if thres1 == 0 and thres2 == 0:
        v = np.median(imgBlur)
        thres1 = int(max(0, (1.0 - sigma) * v))
        thres2 = int(min(255, (1.0 + sigma) * v))

    # Skala 1: resolusi penuh
    edges1 = cv2.Canny(imgBlur, thres1, thres2)

    # Skala 2: resolusi setengah (menangkap tepi berskala besar)
    small = cv2.resize(imgBlur, (0, 0), fx=0.5, fy=0.5)
    edgesSmall = cv2.Canny(small, thres1, thres2)
    edges2 = cv2.resize(edgesSmall, (imgBlur.shape[1], imgBlur.shape[0]))

    # Gabungkan kedua skala
    return cv2.bitwise_or(edges1, edges2)


def biggestContourImproved(contours, minArea=5000):
    """
    Deteksi kontur terbesar yang lebih robust.
    Mencoba beberapa level epsilon adaptif untuk menangani
    perspektif miring dan tepi tidak sempurna.
    """
    biggest = np.array([])
    max_area = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > minArea:
            peri = cv2.arcLength(cnt, True)
            # Coba beberapa epsilon untuk toleransi perspektif
            for eps in [0.02, 0.03, 0.04, 0.05, 0.01]:
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and area > max_area:
                    if cv2.isContourConvex(approx):
                        biggest = approx
                        max_area = area
                        break
    return biggest, max_area


def enhanceForText(imgGray):
    """
    Pipeline untuk dokumen TEKS — hasil bersih seperti fotokopi.
    Input bisa grayscale ATAU BGR (akan dikonversi otomatis).

    Langkah:
      1. Denoise RINGAN  → h=3 agar detail huruf tetap terjaga
      2. CLAHE rendah    → clipLimit=1.5, tidak merusak gradien huruf
      3. Unsharp LEMBUT  → mempertajam tepi tanpa distorsi
      4. Adaptive Threshold dengan blockSize=21, C=10 → teks bersih
      5. Tidak ada medianBlur (mencegah penggabungan stroke huruf)
    """
    # Konversi ke grayscale jika input adalah BGR
    if len(imgGray.shape) == 3:
        imgGray = cv2.cvtColor(imgGray, cv2.COLOR_BGR2GRAY)

    # Langkah 1: Denoise ringan — h=3 menjaga bentuk huruf
    denoised = cv2.fastNlMeansDenoising(imgGray, None, h=3,
                                         templateWindowSize=7, searchWindowSize=21)

    # Langkah 2: CLAHE dengan clip limit rendah — tingkatkan kontras lokal secara halus
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Langkah 3: Unsharp mask lembut — perkuat tepi tanpa merusak lebar stroke
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)

    # Langkah 4: Adaptive threshold dengan parameter bersih
    # blockSize=21 → area blok cukup besar, C=10 → teks putih bersih
    result = cv2.adaptiveThreshold(sharpened, 255,
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY,
                                    blockSize=21,
                                    C=10)

    # Langkah 5: TIDAK ada medianBlur — mencegah penggabungan stroke huruf
    return result


def enhanceForPhoto(imgColor):
    """
    Pipeline untuk dokumen dengan FOTO — preservasi warna + peningkatan kontras.
    Langkah: Denoise → Bilateral → CLAHE (LAB-L channel) → Unsharp
    """
    # Gunakan positional args untuk kompatibilitas OpenCV 4.11+
    # fastNlMeansDenoisingColored(src, dst, h, hColor, templateWindowSize, searchWindowSize)
    denoised = cv2.fastNlMeansDenoisingColored(imgColor, None, 6, 6, 7, 21)
    filtered = cv2.bilateralFilter(denoised, d=9, sigmaColor=75, sigmaSpace=75)

    # CLAHE hanya pada luminance (L) agar warna tetap alami
    lab = cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_enhanced = applyCLAHE(l, clipLimit=2.5)
    result = cv2.cvtColor(cv2.merge([l_enhanced, a, b]), cv2.COLOR_LAB2BGR)

    result = unsharpMask(result, sigma=1.0, strength=0.8)
    return result


def upscaleImage(img, minWidth=1200, minHeight=1600):
    """Upscale gambar ke resolusi minimum menggunakan INTER_CUBIC."""
    h, w = img.shape[:2]
    scale = max(1.0, minWidth / w, minHeight / h)
    if scale > 1.0:
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return img


def saveHighQuality(img, path):
    """Simpan gambar dengan kualitas JPEG maksimum (100)."""
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 100])


def enhanceForTextFast(imgGray):
    """
    Versi CEPAT dari enhanceForText — cocok untuk preview real-time.
    Melewati fastNlMeansDenoising yang lambat, hanya CLAHE + Unsharp + Threshold.
    Input: grayscale ATAU BGR (dikonversi otomatis).
    """
    if len(imgGray.shape) == 3:
        imgGray = cv2.cvtColor(imgGray, cv2.COLOR_BGR2GRAY)

    # CLAHE ringan
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(imgGray)

    # Unsharp lembut
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)

    # Adaptive threshold
    result = cv2.adaptiveThreshold(sharpened, 255,
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY,
                                    blockSize=21, C=10)
    return result


def enhanceForPhotoFast(imgColor):
    """
    Versi CEPAT dari enhanceForPhoto — cocok untuk preview real-time.
    Melewati fastNlMeansDenoisingColored, hanya bilateral + CLAHE LAB + unsharp.
    Input: gambar BGR.
    """
    # Bilateral ringan untuk real-time
    filtered = cv2.bilateralFilter(imgColor, d=5, sigmaColor=50, sigmaSpace=50)

    # CLAHE pada channel L di ruang LAB
    lab = cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    result = cv2.cvtColor(cv2.merge([l_enhanced, a, b]), cv2.COLOR_LAB2BGR)

    # Unsharp lembut
    gaussian = cv2.GaussianBlur(result, (0, 0), 1.5)
    result = cv2.addWeighted(result, 1.4, gaussian, -0.4, 0)
    return result