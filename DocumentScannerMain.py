import cv2
import numpy as np
import utlis
import os
import io
import img2pdf
import pytesseract

from PIL import Image
from datetime import datetime

# ============================================================
# TESSERACT OCR PATH
# ============================================================
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ============================================================
# KONFIGURASI MODE
# ============================================================
MODE = "image"    # webcam | ip_cam | image

# Webcam
WEBCAM_INDEX = 0

# IP CAMERA
IP_CAM_URL = "http://192.168.1.4:8080/video"

# IMAGE MODE
pathImage = "3.jpg"

heightImg = 1080
widthImg  = 720

# ============================================================
# VIDEO SOURCE
# ============================================================
if MODE == "webcam":
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(10, 160)

elif MODE == "ip_cam":

    cap = cv2.VideoCapture(IP_CAM_URL)

    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa konek ke: {IP_CAM_URL}")
        exit(1)

    print(f"[OK] Terhubung ke kamera HP")

else:
    cap = None

# ============================================================
# FOLDER OUTPUT
# ============================================================
os.makedirs("Scanned", exist_ok=True)
os.makedirs("OCR_Text", exist_ok=True)

# ============================================================
# INITIALIZE
# ============================================================
utlis.initializeTrackbars()

cv2.namedWindow("Result", cv2.WINDOW_NORMAL)

# ============================================================
# PDF BUFFER
# ============================================================
pdfPages   = []
notifText  = ""
notifTimer = 0

# ============================================================
# OCR FUNCTION
# ============================================================
def extractTextOCR(image, pageNum):

    text = pytesseract.image_to_string(
        image,
        lang='ind+eng',
        config='--oem 3 --psm 4' # <-- DIUBAH MENJADI PSM 4
    )

    txtPath = f"OCR_Text/halaman_{pageNum}.txt"

    with open(txtPath, "w", encoding="utf-8") as f:
        f.write(text)

    return text, txtPath


# ============================================================
# PROCESS PAGE
# ============================================================
def processScanPage(imgWarpColored, widthImg, heightImg):

    gray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)

    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=3,
        templateWindowSize=7,
        searchWindowSize=21
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)

    sharpened = cv2.addWeighted(
        enhanced,
        1.3,
        gaussian,
        -0.3,
        0
    )

    result = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        5
    )

    result = cv2.resize(
        result,
        (widthImg * 2, heightImg * 2),
        interpolation=cv2.INTER_CUBIC
    )

    return result


# ============================================================
# EXPORT PDF
# ============================================================
def exportPDF(pages, outputDir="Scanned"):

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    pdfPath = os.path.join(
        outputDir,
        f"Dokumen_{timestamp}.pdf"
    )

    jpegBytesList = []

    for pageImg in pages:

        success, buf = cv2.imencode(
            ".jpg",
            pageImg,
            [cv2.IMWRITE_JPEG_QUALITY, 100]
        )

        if success:
            jpegBytesList.append(buf.tobytes())

    with open(pdfPath, "wb") as f:
        f.write(img2pdf.convert(jpegBytesList))

    return pdfPath


# ============================================================
# STATUS BAR
# ============================================================
def drawStatusBar(stackedImage, pdfPages, notifText, notifTimer):

    h, w = stackedImage.shape[:2]

    barH = 45

    overlay = stackedImage.copy()

    cv2.rectangle(
        overlay,
        (0, h - barH),
        (w, h),
        (30, 30, 30),
        cv2.FILLED
    )

    cv2.addWeighted(
        overlay,
        0.85,
        stackedImage,
        0.15,
        0,
        stackedImage
    )

    pageCount = len(pdfPages)

    pageColor = (0, 255, 120) if pageCount > 0 else (180, 180, 180)

    shortcuts = (
        "[S] Scan + OCR | "
        "[P] Save PDF | "
        "[X] Clear | "
        "[Q] Quit"
    )

    cv2.putText(
        stackedImage,
        shortcuts,
        (10, h - barH + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA
    )

    pageLabel = f"Pages: {pageCount}"

    cv2.putText(
        stackedImage,
        pageLabel,
        (w - 180, h - barH + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        pageColor,
        2,
        cv2.LINE_AA
    )

    if notifTimer > 0 and notifText:

        cv2.putText(
            stackedImage,
            notifText,
            (40, 60),
            cv2.FONT_HERSHEY_DUPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    return stackedImage


# ============================================================
# MAIN LOOP
# ============================================================
while True:

    if cv2.getWindowProperty('Result', cv2.WND_PROP_VISIBLE) < 1:
        break

    # ========================================================
    # GET FRAME
    # ========================================================
    if MODE in ("webcam", "ip_cam"):

        success, img = cap.read()

        if not success or img is None:

            print("[WARN] Frame kosong")

            cap.open(
                IP_CAM_URL if MODE == "ip_cam"
                else WEBCAM_INDEX
            )

            continue

    else:

        img = cv2.imread(pathImage)

        if img is None:
            print(f"[ERROR] File tidak ditemukan: {pathImage}")
            break

    img = cv2.resize(img, (widthImg, heightImg))

    imgBlank = np.zeros((heightImg, widthImg, 3), np.uint8)

    # ========================================================
    # PREPROCESS
    # ========================================================
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    imgBlur = cv2.bilateralFilter(
        imgGray,
        d=9,
        sigmaColor=75,
        sigmaSpace=75
    )

    try:
        thres = utlis.valTrackbars()

    except cv2.error:
        break

    imgThreshold = utlis.multiScaleCanny(
        imgBlur,
        thres[0],
        thres[1]
    )

    kernel = np.ones((5, 5))

    imgDial = cv2.dilate(
        imgThreshold,
        kernel,
        iterations=2
    )

    imgThreshold = cv2.erode(
        imgDial,
        kernel,
        iterations=1
    )

    # ========================================================
    # CONTOURS
    # ========================================================
    imgContours = img.copy()
    imgBigContour = img.copy()

    contours, _ = cv2.findContours(
        imgThreshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        imgContours,
        contours,
        -1,
        (0, 255, 0),
        10
    )

    biggest, maxArea = utlis.biggestContourImproved(contours)

    if biggest.size == 0:
        biggest, maxArea = utlis.biggestContour(contours)

    imgWarpColored  = imgBlank.copy()
    imgWarpGray     = imgBlank.copy()
    imgAdaptiveThre = imgBlank.copy()

    # ========================================================
    # LOGIKA PERBAIKAN WARP
    # ========================================================
    luas_gambar = widthImg * heightImg
    area_kontur = cv2.contourArea(biggest) if biggest.size != 0 else 0

    # Syarat Warp: Kontur harus ada DAN ukurannya minimal 30% dari total gambar
    if biggest.size != 0 and area_kontur > (luas_gambar * 0.3):

        biggest = utlis.reorder(biggest)

        cv2.drawContours(
            imgBigContour,
            biggest,
            -1,
            (0, 255, 0),
            20
        )

        imgBigContour = utlis.drawRectangle(
            imgBigContour,
            biggest,
            2
        )

        pts1 = np.float32(biggest)

        pts2 = np.float32([
            [0, 0],
            [widthImg, 0],
            [0, heightImg],
            [widthImg, heightImg]
        ])

        matrix = cv2.getPerspectiveTransform(pts1, pts2)

        imgWarpColored = cv2.warpPerspective(
            img,
            matrix,
            (widthImg, heightImg)
        )

        imgWarpColored = imgWarpColored[
            20:imgWarpColored.shape[0]-20,
            20:imgWarpColored.shape[1]-20
        ]

        imgWarpColored = cv2.resize(
            imgWarpColored,
            (widthImg, heightImg)
        )

        imgWarpGray = cv2.cvtColor(
            imgWarpColored,
            cv2.COLOR_BGR2GRAY
        )

        imgAdaptiveThre = cv2.adaptiveThreshold(
            imgWarpGray,
            255,
            1,
            1,
            7,
            2
        )

        imgAdaptiveThre = cv2.bitwise_not(imgAdaptiveThre)

        imgAdaptiveThre = cv2.medianBlur(
            imgAdaptiveThre,
            3
        )

    else:
        # Jika kontur kecil / gambar sudah rata
        imgWarpColored = img.copy()
        imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)
        
        imgAdaptiveThre = cv2.adaptiveThreshold(
            imgWarpGray,
            255,
            1,
            1,
            7,
            2
        )
        imgAdaptiveThre = cv2.bitwise_not(imgAdaptiveThre)
        imgAdaptiveThre = cv2.medianBlur(imgAdaptiveThre, 3)

        cv2.putText(
            imgBigContour,
            "FULL IMAGE (NO WARP)",
            (40, heightImg // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            3,
            cv2.LINE_AA
        )

    # ========================================================
    # STACK DISPLAY
    # ========================================================
    imageArray = (
        [img, imgGray, imgThreshold, imgContours],
        [imgBigContour, imgWarpColored, imgWarpGray, imgAdaptiveThre]
    )

    labels = [
        ["Original", "Gray", "Threshold", "Contours"],
        ["Detected", "Warp", "Warp Gray", "Adaptive"]
    ]

    stackedImage = utlis.stackImages(
        imageArray,
        0.6,
        labels
    )

    if notifTimer > 0:
        notifTimer -= 1

    stackedImage = drawStatusBar(
        stackedImage,
        pdfPages,
        notifText,
        notifTimer
    )

    cv2.imshow("Result", stackedImage)

    # ========================================================
    # KEYBOARD
    # ========================================================
    key = cv2.waitKey(1) & 0xFF

    # ========================================================
    # SAVE PAGE + OCR
    # ========================================================
    if key == ord('s'):
        
        # Validasi biggest.size dihilangkan agar mode "FULL IMAGE" tetap bisa disave
        processedPage = processScanPage(
            imgWarpColored,
            widthImg,
            heightImg
        )

        pdfPages.append(processedPage)

        pageNum = len(pdfPages)

        jpgPath = f"Scanned/halaman_{pageNum}.jpg"

        cv2.imwrite(
            jpgPath,
            processedPage,
            [cv2.IMWRITE_JPEG_QUALITY, 100]
        )

        # =================================================
        # OCR
        # =================================================
        ocrText, txtPath = extractTextOCR(
            processedPage,
            pageNum
        )

        print("\n========== HASIL OCR ==========")
        print(ocrText[:3000])
        print("================================\n")

        print(f"[OCR] Text saved: {txtPath}")

        notifText = f"Halaman {pageNum} + OCR berhasil!"

        notifTimer = 60

        print(f"[OK] Scan saved: {jpgPath}")

    # ========================================================
    # EXPORT PDF
    # ========================================================
    elif key == ord('p'):

        if len(pdfPages) == 0:

            notifText = "Buffer kosong!"

            notifTimer = 60

        else:

            pdfPath = exportPDF(
                pdfPages,
                outputDir="Scanned"
            )

            totalPages = len(pdfPages)

            pdfPages.clear()

            notifText = f"PDF saved ({totalPages} pages)"

            notifTimer = 120

            print(f"[OK] PDF saved: {pdfPath}")

    # ========================================================
    # CLEAR BUFFER
    # ========================================================
    elif key == ord('x'):

        cleared = len(pdfPages)

        pdfPages.clear()

        notifText = f"{cleared} halaman dihapus"

        notifTimer = 60

        print(f"[OK] Buffer cleared")

    # ========================================================
    # QUIT
    # ========================================================
    elif key == ord('q'):

        break

    elif key == 27:

        break

# ============================================================
# CLEANUP
# ============================================================
if cap is not None:
    cap.release()

cv2.destroyAllWindows()

print("[OK] Program selesai")