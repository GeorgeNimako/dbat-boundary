# search_thesis.py
import docx

path = r"C:\Users\kofyf\Documents\MPhil Thesis\DBAT_CVPR_Manuscript.docx"
terms = ["4050", "5050", "vram", "gpu memory", "threshold", "0.5",
         "0.4", "0.2", "regulariz", "batch size", "mixed precision", "amp"]

doc = docx.Document(path)
for i, p in enumerate(doc.paragraphs):
    low = p.text.lower()
    hit = [t for t in terms if t in low]
    if hit:
        print(f"[para {i}] ({', '.join(hit)})")
        print(f"    {p.text[:200]}")
        print()