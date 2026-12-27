readme = """# Neural texture compression experiment

| Material (1K) | Lowest PSNR | Size | BC7 |
|---|---|---|---|
| WoodFloor051 | 41.3 dB | 460 KB | 3072 KB |
| Bricks097 | 35.2 dB | 908 KB | 1536 KB |

No mipmaps yet. Real-time speed not tested.

Wood:
python neural_texture_v3.py wood/*_Color.png wood/*_NormalGL.png wood/*_Roughness.png --down 8 --channels 12 --hi 1 --steps 30000

Bricks:
python neural_texture_v3.py mat/*_Color.png mat/*_NormalGL.png mat/*_Roughness.png --down 4 --channels 12 --hi 4 --normal-weight 1.5 --steps 30000

Textures from ambientCG.
"""
open("README.md", "w").write(readme)

!zip project.zip neural_texture_v3.py auto_budget.py README.md result_*.png

from google.colab import files
files.download("project.zip")
