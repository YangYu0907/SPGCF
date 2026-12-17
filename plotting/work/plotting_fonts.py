"""Bind the same four Times New Roman faces for both renderers."""
import os
from pathlib import Path
from matplotlib import font_manager as fm
FILES = ('times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf')

def register():
    folder = Path(os.environ['SPGCF_FONT_DIR'])
    manager = fm.fontManager
    # Explicit font selection also takes precedence over a different installed release.
    manager.ttflist[:] = [f for f in manager.ttflist if f.name.casefold() != 'times new roman']
    for file in FILES:
        p=folder/file
        manager.addfont(str(p))
        if manager.ttflist[-1].name!='Times New Roman':
            raise ValueError(f'{file} is not Times New Roman')
    for style,weight,file in [('normal','normal',FILES[0]),('normal','bold',FILES[1]),
                              ('italic','normal',FILES[2]),('italic','bold',FILES[3])]:
        actual = fm.findfont(fm.FontProperties(family=['Times New Roman'],style=style,weight=weight),
                             fallback_to_default=False)
        if not (folder/file).samefile(actual):
            raise RuntimeError(f'Unexpected font for {style}/{weight} ({actual})')
