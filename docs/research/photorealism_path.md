# Chemin vers le photoréalisme — recherche (training-free, CPU)

## Pourquoi les rendus actuels "sentent le 3D/SVG"
1. **Couleur** : tonemap linéaire/soft-shoulder → pas de courbe filmique (noirs relevés, hautes lumières compressées comme du CG).
2. **Optique** : aucune empreinte d'appareil photo (aberration chromatique, flare, vignettage optique, grain de capteur, DOF par calibration de profondeur).
3. **Micro-texture** : fbm isotrope → ni fibres orientées (fourrure/cheveux), ni pores, ni variation de micro-relief. Les surfaces paraissent "clay render".
4. **Éclairage** : 3-4 lumières explicites → pas d'illumination indirecte, pas de bounce coloré (la photo a une composante dominante ambiante douce).

## Techniques retenues (classiques, sans entraînement)
- **Efros & Leung 1999 / Efros & Freeman 2001 (image quilting)** : synthèse de texture non-paramétrique — utile si on veut dupliquer une texture *procédurale* (jamais une photo, conforme au contrat). À intégrer plus tard comme générateur de tuiles.
- **Kajiya-Kay 1989** : ombrage anisotrope des poils (spéculaire ∝ sin(t,v)) — une version 2D par décalage de bruit orienté suffit visuellement.
- **ACES filmic tonemap** (Academy, 2014) : courbe standard du cinéma ; c'est LA signature "photo/CG film" par rapport au linéaire.
- **Pipeline capteur** : aberration chromatique radiale, flare/glare en seuil doux, grain de capteur (Poisson approx.), micro-lentille (vignette cos^4), micro-contraste local (unsharp guidé) → la "signature photo".
- **Reighns/Debevec approx. du bounce** : ajouter une composante ambiante teintée par la couleur moyenne de la scène (cheap GI fake).

## Plan d'implémentation
`visual/photo.py` — passe "caméra" après `render_field` :
1. ACES filmic (fitted curve Narkowicz).
2. Fake GI : élévation des ombres teintée par la couleur moyenne (fill photographique).
3. Aberration chromatique radiale + flare doux sur les hautes lumières.
4. Micro-contraste local (unsharp à grande échelle, masqué).
5. Grain de capteur + bruit de chroma.
6. Vignettage optique cos^4.
7. Fibres anisotropes (fourrure) : bruit orienté multi-échelle dans un champ de flux donné par la scène (optionnel, par matériau).

Intégration : `post.camera: true` dans la scène → appliqué en fin de pipeline.


## État (v0.6.1)
- [x] ACES filmic, fill, micro-contraste, AC, flare, vignette optique, grain capteur — `visual/photo.py` + `post.camera`
- [x] Fibres anisotropes (`fiber*` matériaux, `fiber_layer` vectorisé) — fourrure du chat via MCP
- [ ] Quilting de textures procédurales (Efros-Freeman) comme générateur de tuiles
- [ ] Benchmark honnête des 10 prompts d'acceptation
