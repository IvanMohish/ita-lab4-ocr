"""Розмиття персональних даних (ПІБ і телефони третіх осіб) на фото накладної перед публікацією.
Області задано вручну (полігони по нахилу рядків), координати перевірено візуально."""
import cv2
import numpy as np

REGIONS = {   # оригінали 3024x4032 (iPhone, HEIC -> JPG без EXIF)
    "receipt_1_normal": {
        "sender_name":  [(975, 1500), (1700, 1460), (1700, 1512), (975, 1558)],
        "sender_phone": [(970, 1625), (1325, 1612), (1325, 1680), (970, 1692)],
        "recv_name":    [(960, 1778), (1350, 1766), (1350, 1858), (960, 1872)],
        "recv_phone":   [(960, 2040), (1325, 2035), (1325, 2140), (960, 2145)],
        "agent_name":   [(960, 2872), (1680, 2858), (1680, 2905), (960, 2925)],
    },
    "receipt_2_angle_glare": {
        "sender_name":  [(1125, 1465), (1770, 1495), (1770, 1565), (1125, 1530)],
        "sender_phone": [(1130, 1578), (1465, 1590), (1465, 1670), (1130, 1658)],
        "recv_name":    [(1135, 1775), (1490, 1785), (1490, 1860), (1135, 1850)],
        "recv_phone":   [(1165, 1995), (1505, 2005), (1505, 2095), (1165, 2085)],
        "agent_name":   [(1255, 2800), (1965, 2745), (1965, 2835), (1255, 2885)],
    },
    "receipt_3_low_light": {
        "sender_name":  [(1030, 1355), (1740, 1320), (1740, 1375), (1030, 1408)],
        "sender_phone": [(1025, 1462), (1365, 1455), (1365, 1520), (1025, 1530)],
        "recv_name":    [(1030, 1650), (1380, 1640), (1380, 1700), (1030, 1710)],
        "recv_phone":   [(1010, 1850), (1370, 1850), (1370, 1955), (1010, 1958)],
        "agent_name":   [(1000, 2672), (1730, 2660), (1730, 2712), (1000, 2722)],
    },
}


def redact(src, dst, regions):
    img = cv2.imread(src)
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=40)
    blurred = cv2.GaussianBlur(blurred, (0, 0), sigmaX=40)
    mask = np.zeros(img.shape[:2], np.uint8)
    for poly in regions.values():
        cv2.fillPoly(mask, [np.array(poly, np.int32)], 255)
    mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    out = np.where(mask[..., None] == 255, blurred, img)
    cv2.imwrite(dst, out, [cv2.IMWRITE_JPEG_QUALITY, 92])


SRC = {"receipt_1_normal": "data_raw/full_1_normal.jpg",
       "receipt_2_angle_glare": "data_raw/full_2_angle_glare.jpg",
       "receipt_3_low_light": "data_raw/full_3_low_light.jpg"}

if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    for name, regs in REGIONS.items():
        redact(SRC[name], f"data/{name}.jpg", regs)
        print("ok", name)
