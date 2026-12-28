"""Logo de canobsIA : l'arbre du logo de canobsR redessiné avec des 0 et des 1 qui défilent.

Auteur : PPierre22
Usage  : python logo_canobsIA.py <logo.png de canobsR> <dossier de sortie>
Sorties : logo.png (image fixe) et logo.gif (animation en boucle).
Dépendances : numpy, scipy, pillow, police DejaVu Sans Mono Bold.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

src, out = sys.argv[1:3]
POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
CW, CH = 12, 16            # cellule d'un caractère (px, à la taille du logo d'origine)
N, PAS_MS = 32, 90         # images de l'animation, durée d'une image
LARGEUR_GIF = 436
ORANGE = (243, 128, 48)
rng = np.random.default_rng(22)

# --- 1. Éléments du logo de canobsR ----------------------------------------------------------------------------------
im = Image.open(src).convert("RGBA").crop((64, 0, 938, 1018))
A = np.asarray(im).astype(np.int16)
H, W = A.shape[:2]
r, g, b = A[..., 0], A[..., 1], A[..., 2]
yy, xx = np.mgrid[:H, :W]

HEX = [(436, 0), (873, 263), (873, 755), (436, 1017), (1, 755), (1, 263)]


def polygone(pts, k=4):
    m = Image.new("L", (W * k, H * k))
    ImageDraw.Draw(m).polygon([(x * k, y * k) for x, y in pts], fill=255)
    return np.asarray(m.resize((W, H), Image.LANCZOS)) / 255.0


def retrait(pts, f):
    cx, cy = 437, 509
    return [(cx + (x - cx) * f, cy + (y - cy) * f) for x, y in pts]


hexa, dedans = polygone(HEX), polygone(retrait(HEX, 0.956))

vert_fonce = (r < 45) & (g > 40) & (g < 95) & (b > 25) & (b < 80) & (g > r + 20)
noir = (r < 40) & (g < 40) & (b < 40)
vert_clair = (g > 130) & (g > r + 35) & (g > b + 60)
ciel = np.abs(A[..., :3] - np.array([200, 156, 40])).sum(-1) < 60

houppier = ~ciel & (dedans > 0.99) & (yy > 95) & (yy < 436) & (xx > 85) & (xx < 765)
houppier &= ~((r > 165) & (g > 130) & (b < 150))               # sable et reflets du fond
tronc = vert_fonce & (yy >= 380) & (yy < 540) & (xx > 250) & (xx < 625)
fut = (xx >= 405) & (xx <= 436) & (yy >= 530) & (yy < 742)
arbre = houppier | tronc | fut
lab, n = ndi.label(arbre)
tailles = ndi.sum(arbre, lab, np.arange(1, n + 1))
arbre = np.isin(lab, 1 + np.flatnonzero(tailles > 150))

lettres = vert_fonce & (yy > 512) & (yy < 665) & ((xx < 360) | (xx > 645))
anneaux = vert_clair & (yy > 470) & (yy < 725) & (xx > 432)
drone = noir & (yy > 520) & (yy < 712) & (xx > 420) & (xx < 640)
drone = ndi.binary_closing(drone, iterations=2)
# « IA » à la place du R : le I prolonge le tronc
ia = polygone([(405, 752), (437, 752), (437, 886), (405, 886)])
ia = np.maximum(ia, polygone([(455, 886), (498, 752), (529, 752), (572, 886), (541, 886), (532, 856), (495, 856),
                              (486, 886)]) * (1 - polygone([(502, 832), (525, 832), (513.5, 792)])))


def doux(m, s=0.8):
    return ndi.gaussian_filter(m.astype(float), s)


lum = ndi.gaussian_filter((0.3 * r + 0.59 * g + 0.11 * b) / 255.0, 3)
lum = np.where(yy < 436, np.clip(0.62 + 0.9 * (lum - 0.25), 0.5, 1.0), 0.95)     # relief du houppier d'origine

# --- 2. Grille de 0 et de 1 ------------------------------------------------------------------------------------------
nl, nc = H // CH + 1, W // CW + 1
police = ImageFont.truetype(POLICE, 17)
glyphes = []
for c in "01":
    t = Image.new("L", (CW, CH))
    ImageDraw.Draw(t).text((CW / 2, CH / 2), c, font=police, fill=255, anchor="mm")
    glyphes.append(np.asarray(t) / 255.0)
glyphes = np.array(glyphes)
chiffres = rng.integers(0, 2, (nl, nc))
bascule = rng.integers(0, N, (nl, nc))                 # image où le chiffre change (puis revient N/2 images après)
change = rng.random((nl, nc)) < 0.35
PERIODE = 32                                           # lignes entre deux gouttes d'une colonne
phase = rng.integers(0, PERIODE, nc)
tours = rng.choice([1, 1, 2], nc)                      # tours entiers par boucle : la boucle se referme sans saut


def image(t):
    ch = np.where(change & (((t - bascule) % N) < N // 2), 1 - chiffres, chiffres)
    tete = phase + tours * PERIODE * t / N
    recul = (tete[None, :] - np.arange(nl)[:, None]) % PERIODE        # distance derrière la tête de la goutte
    trainee = np.exp(-recul / 7.0)
    blanc = np.clip(1 - recul / 1.6, 0, 1)
    car = glyphes[ch].transpose(0, 2, 1, 3).reshape(nl * CH, nc * CW)[:H, :W]
    agr = lambda v: np.kron(v, np.ones((CH, CW)))[:H, :W]
    tr, bl = agr(trainee), agr(blanc)

    ma = doux(arbre)
    fond = np.stack([np.full((H, W), 3.0), 16 + 10 * yy / H, np.full((H, W), 12.0)], -1)
    pluie = (car * (0.05 + 0.20 * tr) * (1 - ma))[..., None] * np.array([30, 200, 90])
    vert = np.array([40, 235, 100])
    corps = (ma * 0.20 * lum)[..., None] * vert                       # silhouette sombre sous les chiffres
    val = ma * car * lum * (0.74 + 0.36 * tr)
    img = fond + pluie + corps + val[..., None] * vert + (ma * car * bl)[..., None] * np.array([190, 60, 150])
    for m, coul in ((anneaux, (72, 160, 62)), (drone, (232, 255, 238)), (lettres, (232, 255, 238))):
        a = doux(m)[..., None]
        img = img * (1 - a) + a * np.array(coul)
    img = img * (1 - ia[..., None]) + ia[..., None] * np.array([232, 255, 238])
    img = img * dedans[..., None] + (1 - dedans[..., None]) * np.array(ORANGE)
    rgba = np.dstack([np.clip(img, 0, 255), hexa * 255]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


# --- 3. Fichiers -----------------------------------------------------------------------------------------------------
image(5).save(os.path.join(out, "logo.png"))
if "--fixe" in sys.argv:
    sys.exit()

taille = (LARGEUR_GIF, round(H * LARGEUR_GIF / W))
im_n = [image(t).resize(taille, Image.LANCZOS) for t in range(N)]
planche = Image.new("RGB", (taille[0] * 4, taille[1]))
for i in range(4):
    planche.paste(im_n[i * N // 4].convert("RGB"), (i * taille[0], 0))
palette = planche.quantize(63, method=Image.Quantize.MEDIANCUT)
images = []
for x in im_n:
    q = np.asarray(x.convert("RGB").quantize(palette=palette, dither=Image.Dither.NONE)).copy()
    q[np.asarray(x)[..., 3] < 128] = 63
    p = Image.fromarray(q, "P")
    p.putpalette(palette.getpalette()[:189] + [0, 0, 0])
    images.append(p)
images[0].save(os.path.join(out, "logo.gif"), save_all=True, append_images=images[1:], duration=PAS_MS, loop=0,
               transparency=63, disposal=1, optimize=False)
