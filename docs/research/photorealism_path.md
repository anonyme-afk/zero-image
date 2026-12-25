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


## Recherche complémentaire (v0.6.2)

Sources consultées :
- Chaos — *Introduction to photo realistic rendering* : la lumière est atténuée ET diffusée dans les milieux
  (peau, cire, marbre) → **subsurface scattering** [cite:709fc984-1][cite:709fc984-3].
- *The CG World — A Guide to Photorealism* : les premiers shaders imitaient la lumière par des compromis
  grossiers ; le photoréalisme vient de la marche vers la physique (transfert radiatif, path tracing)
  [cite:709fc984-2].
- Ulyanov et al., *Deep Image Prior* (CVPR 2018) : un réseau **non entraîné** capture déjà des statistiques
  d'image bas niveau — mais il faut une image cible à inverser ; ce n'est pas un générateur texte→image
  [cite:006d75b0-1][cite:006d75b0-2].

Conclusion honnête : sans modèle entraîné ni photo de référence, il n'existe pas de méthode connue qui
produise des photographies arbitraires au niveau d'un modèle de diffusion. Le seul chemin praticable est
**physique + détail authored par le LLM** : rapprocher le shading de la physique (SSS, bump réel, DOF,
transport de lumière) et donner au LLM des briques pour décrire des scènes riches.

## Couches ajoutées en v0.6.2

- **Bump mapping** depuis les textures quiltées : le gradient de luminance de la texture incline la normale
  avant l'éclairage → relief réel (gradient moyen ×1.6 sur panneau bois : 0.0256 → 0.0406).
- **Subsurface wrap** (`sss` 0..1) : terme diffus enveloppant + diffusion rougeâtre au terminateur
  (peau/cire/marbre) — luminance moyenne 0.367 → 0.383, p95 0.597 → 0.642 sur la sonde.
- **DOF depuis le z-buffer de scène** (`camera.dof`, `camera.focus`) : flou variable selon la profondeur
  normalisée des formes — gradient du fond ×0.71 (0.040 → 0.0285).
- **Light bleed** (`camera.bleed`) : version bon marché du transport indirect — la couleur floue de la
  scène est réinjectée dans les zones sombres (moyenne 0.0103 → 0.0146 sur sonde nuit).
