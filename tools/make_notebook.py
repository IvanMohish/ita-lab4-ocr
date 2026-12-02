"""Генерує Lab4_OCR_Mohish.ipynb (ЛР4, OCR, варіант 10 — пікселізація)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# ЛР4. Розробка сервісу оптичного розпізнавання тексту (OCR) на Python (частина 1)
**Дисципліна:** Інтелектуальні технології автоматизації
**Виконав:** Могіш Іван Васильович, група ІСТ-41
**Варіант 10:** пікселізація (втрата роздільної здатності) — зменшення фото в N разів і повернення до оригінального розміру; N = 2, 3, 4, …

**Тестові дані:** три фотографії однієї експрес-накладної «Нова Пошта» (термодрук) за різних умов зйомки:
1. `receipt_1_normal` — достатнє освітлення, зйомка зверху;
2. `receipt_2_angle_glare` — зйомка під кутом, блік від лампи;
3. `receipt_3_low_light` — слабке освітлення.

ПІБ і телефони третіх осіб на фото розмито до публікації (персональні дані).""")

md("## Крок 1. Встановлення залежностей")
code("""# У Colab opencv-python і matplotlib вже є; easyocr потрібно доінсталювати
!pip install -q easyocr opencv-python matplotlib""")

md("## Крок 2. Завантаження тестових даних та імпорт бібліотек")
code("""import os, json, time, urllib.request
import cv2
import numpy as np
import easyocr
import matplotlib.pyplot as plt
import torch

# Тестові фото беремо з репозиторію GitHub (щоб блокнот виконувався повністю «Run all»)
REPO_RAW = "https://raw.githubusercontent.com/IvanMohish/ita-lab4-ocr/main/data/"
IMAGES = {
    "receipt_1_normal": "Нормальне освітлення",
    "receipt_2_angle_glare": "Під кутом, блік",
    "receipt_3_low_light": "Слабке освітлення",
}
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
for name in IMAGES:
    path = f"data/{name}.jpg"
    if not os.path.exists(path):
        urllib.request.urlretrieve(REPO_RAW + f"{name}.jpg", path)
    print(f"[+] {path}: {os.path.getsize(path) // 1024} КБ")

IMAGE_PATH = "data/receipt_1_normal.jpg"   # основне зображення (крок 2 методички)
print("GPU доступний:", torch.cuda.is_available())""")

md("""## Крок 3. Попередня обробка (Computer Vision)
`cv2.imread` зчитує файл у матрицю NumPy (формат BGR). Для OCR зображення переводимо у відтінки сірого (`COLOR_BGR2GRAY`), для відображення — у RGB.""")
code("""def load_image(path):
    img = cv2.imread(path)                              # матриця H x W x 3 (BGR)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)        # відтінки сірого -> у розпізнавач
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # RGB -> для matplotlib
    return img, gray, rgb

data = {name: load_image(f"data/{name}.jpg") for name in IMAGES}
img, gray_img, img_rgb = data["receipt_1_normal"]
print("Розмір основного зображення:", img.shape, "| у відтінках сірого:", gray_img.shape)

fig, axes = plt.subplots(2, 3, figsize=(15, 13))
for col, (name, title) in enumerate(IMAGES.items()):
    _, g, rgb = data[name]
    axes[0, col].imshow(rgb); axes[0, col].set_title(f"{title} (RGB)")
    axes[1, col].imshow(g, cmap="gray"); axes[1, col].set_title(f"{title} (Grayscale)")
for ax in axes.ravel(): ax.axis("off")
plt.tight_layout(); plt.show()""")

md("""## Крок 4. Ініціалізація розпізнавача та виконання OCR
`easyocr.Reader(['uk', 'en'])` завантажує моделі детекції (CRAFT) і розпізнавання для української та англійської мов. `readtext()` повертає список кортежів `(рамка, текст, впевненість)`.""")
code("""print("[*] Ініціалізація моделей EasyOCR...")
reader = easyocr.Reader(['uk', 'en'], gpu=torch.cuda.is_available())

def run_ocr(gray):
    t0 = time.time()
    res = reader.readtext(gray)
    return res, time.time() - t0

def stats(res):
    \"\"\"Кількість блоків, слів і середня впевненість (Average Confidence Score).\"\"\"
    words = sum(len(t.split()) for _, t, _ in res)
    avg = sum(c for _, _, c in res) / len(res) if res else 0.0
    return len(res), words, avg

print("[*] Виконання розпізнавання тексту...")
ocr = {}
for name in IMAGES:
    ocr[name], dt = run_ocr(data[name][1])
    n, w, a = stats(ocr[name])
    print(f"[+] {name}: знайдено {n} текстових блоків, {w} слів, середня впевненість {a:.3f} ({dt:.1f} с)")""")

md("""## Крок 5. Візуалізація та верифікація результатів
Зелена рамка — блок із впевненістю > 0.3 (потрапляє в результат), червона — відкинутий блок (≤ 0.3, «інформаційне сміття»).""")
code("""CONF_MIN = 0.3

def draw_boxes(rgb, res):
    out = rgb.copy()
    for bbox, text, conf in res:
        pts = np.array(bbox, dtype=np.int32)
        color = (0, 200, 0) if conf > CONF_MIN else (255, 0, 0)
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)
    return out

name = "receipt_1_normal"
print(f"Розпізнані блоки ({name}), впевненість > {CONF_MIN}:")
extracted_text_lines = []
for bbox, text, confidence in ocr[name]:
    if confidence > CONF_MIN:
        extracted_text_lines.append(text)
        print(f"Текст: {text} | Точність: {confidence:.2f}")
dropped = [(t, c) for _, t, c in ocr[name] if c <= CONF_MIN]
print(f"\\nВідкинуто блоків (≤ {CONF_MIN}): {len(dropped)} ->", [f"{t} ({c:.2f})" for t, c in dropped])

fig, axes = plt.subplots(1, 2, figsize=(16, 11))
axes[0].imshow(data[name][2]); axes[0].set_title("Оригінальне зображення")
axes[1].imshow(draw_boxes(data[name][2], ocr[name])); axes[1].set_title("Результат сегментації OCR")
for ax in axes: ax.axis("off")
plt.tight_layout(); plt.show()""")
code("""# Сегментація для двох інших фото (різні умови зйомки)
fig, axes = plt.subplots(1, 2, figsize=(16, 11))
for ax, name in zip(axes, ["receipt_2_angle_glare", "receipt_3_low_light"]):
    n, w, a = stats(ocr[name])
    ax.imshow(draw_boxes(data[name][2], ocr[name])); ax.axis("off")
    ax.set_title(f"{IMAGES[name]}: {n} блоків, сер. впевненість {a:.2f}")
plt.tight_layout(); plt.show()

print(f"{'Зображення':<24}{'Блоків':>8}{'Слів':>7}{'> 0.3':>7}{'Сер. впевн.':>13}")
for name in IMAGES:
    n, w, a = stats(ocr[name])
    good = sum(1 for _, _, c in ocr[name] if c > CONF_MIN)
    print(f"{name:<24}{n:>8}{w:>7}{good:>7}{a:>13.3f}")""")

md("## Крок 6. Експорт сирого тексту для наступного етапу (IDP)")
code("""full_raw_text = "\\n".join(extracted_text_lines)
output_filename = "ocr_result.txt"
with open(output_filename, "w", encoding="utf-8") as file:
    file.write(full_raw_text)

# Додатково: JSON з координатами і впевненістю для всіх трьох фото (для LLM у частині 2)
export = {name: [{"text": t, "confidence": round(float(c), 4), "bbox": [[int(x), int(y)] for x, y in b]}
                 for b, t, c in ocr[name]] for name in IMAGES}
with open("results/ocr_results.json", "w", encoding="utf-8") as f:
    json.dump(export, f, ensure_ascii=False, indent=1)

print(f"\\n[✓] Сирий текст успішно збережено у файл: {output_filename}")
print("[✓] Повні результати (3 фото, bbox + confidence): results/ocr_results.json")
print("-" * 30)
print(full_raw_text[:200] + "...\\n[Кінець фрагмента]")""")

md("""## Крок 7. Дослідження впливу деградації: пікселізація (варіант 10)
Зображення зменшується в **N** разів (`cv2.resize`, `INTER_AREA`) і повертається до вихідного розміру (`INTER_NEAREST`) — кожен «піксель» стає квадратом N×N, дрібні деталі літер втрачаються.
Початково N = 2, крок +1. Цикл зупиняється, коли середня впевненість падає нижче **0.40** або кількість розпізнаних слів зменшується на **50 %** відносно оригіналу.""")
code("""def pixelate(gray, n):
    \"\"\"Пікселізація: зменшення в n разів і повернення до оригінального розміру.\"\"\"
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // n), max(1, h // n)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

base_name = "receipt_1_normal"
base_gray = data[base_name][1]
base_blocks, base_words, base_conf = stats(ocr[base_name])

threshold_confidence = 0.40
words_limit = 0.5 * base_words
rows = [{"N": 1, "res": f"{base_gray.shape[1]}x{base_gray.shape[0]}", "blocks": base_blocks,
         "words": base_words, "conf": base_conf, "results": ocr[base_name]}]
degraded = {1: base_gray}

current_confidence, current_words = base_conf, base_words
parametr = 1                      # оригінал; перший крок циклу дасть N = 2
print(f"[*] Пошук межі відмовостійкості (поріг: {threshold_confidence}, межа слів: {words_limit:.0f})...")
print(f"Оригінал | блоків: {base_blocks} | слів: {base_words} | впевненість: {base_conf:.3f}")
while current_confidence >= threshold_confidence and current_words > words_limit and parametr < 40:
    parametr += 1                                  # крок +1 згідно з варіантом
    degraded_img = pixelate(base_gray, parametr)   # 1. спотворення
    results = reader.readtext(degraded_img)        # 2. OCR
    n_blocks, current_words, current_confidence = stats(results)   # 3. середня впевненість
    h, w = base_gray.shape
    rows.append({"N": parametr, "res": f"{w // parametr}x{h // parametr}", "blocks": n_blocks,
                 "words": current_words, "conf": current_confidence, "results": results})
    degraded[parametr] = degraded_img
    print(f"Параметр N: {parametr} ({w // parametr}x{h // parametr}) | блоків: {n_blocks} | "
          f"слів: {current_words} ({current_words / base_words:.0%}) | Впевненість: {current_confidence:.3f}")

reason = ("середня впевненість < 0.40" if current_confidence < threshold_confidence
          else "кількість слів зменшилась на 50 %" if current_words <= words_limit else "досягнуто ліміту циклу")
print(f"\\n[!] Межа досягнута при N = {parametr}: {reason}")""")
code("""# Таблиця результатів експерименту
print(f"{'N':>3} {'Роздільність':>13} {'Блоків':>7} {'Слів':>5} {'% слів':>7} {'Сер. впевн.':>12}")
for r in rows:
    print(f"{r['N']:>3} {r['res']:>13} {r['blocks']:>7} {r['words']:>5} {r['words'] / base_words:>7.0%} {r['conf']:>12.3f}")

with open("results/pixelation_experiment.json", "w", encoding="utf-8") as f:
    json.dump([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "results"} for r in rows],
              f, ensure_ascii=False, indent=1)

# Графіки динаміки
Ns = [r["N"] for r in rows]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
ax1.plot(Ns, [r["conf"] for r in rows], "o-", color="tab:blue")
ax1.axhline(threshold_confidence, color="tab:red", ls="--", label="поріг 0.40")
ax1.set_xlabel("N (коефіцієнт зменшення)"); ax1.set_ylabel("Середня впевненість"); ax1.set_title("Average Confidence Score")
ax1.set_xticks(Ns); ax1.grid(alpha=.3); ax1.legend()
ax2.plot(Ns, [r["words"] for r in rows], "s-", color="tab:green")
ax2.axhline(words_limit, color="tab:red", ls="--", label="50 % слів оригіналу")
ax2.set_xlabel("N (коефіцієнт зменшення)"); ax2.set_ylabel("Кількість слів"); ax2.set_title("Розпізнані слова")
ax2.set_xticks(Ns); ax2.grid(alpha=.3); ax2.legend()
plt.tight_layout(); plt.show()""")
code("""# Візуалізація: оригінал, проміжний крок і межа (фрагмент «шапки» накладної для наочності)
show = sorted({1, rows[len(rows) // 2]["N"], rows[-1]["N"]})
y0, y1, x0, x1 = 650, 1450, 900, 1950
fig, axes = plt.subplots(1, len(show), figsize=(6 * len(show), 8))
for ax, n in zip(axes, show):
    r = next(r for r in rows if r["N"] == n)
    vis = cv2.cvtColor(degraded[n], cv2.COLOR_GRAY2RGB)
    vis = draw_boxes(vis, r["results"])[y0:y1, x0:x1]
    ax.imshow(vis); ax.axis("off")
    ax.set_title(f"N = {n}: слів {r['words']}, впевненість {r['conf']:.2f}")
plt.tight_layout(); plt.show()

# Що саме «ламається»: тексти найкращих блоків оригіналу проти межового N
last = rows[-1]
print(f"Приклади розпізнаного тексту при N = {last['N']}:")
for _, t, c in sorted(last["results"], key=lambda x: -x[2])[:12]:
    print(f"  {t!r:<40} {c:.2f}")""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}, "accelerator": "GPU"}
nbf.write(nb, "Lab4_OCR_Mohish.ipynb")
print("cells:", len(C))
