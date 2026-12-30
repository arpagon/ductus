# Third-party notices

The [MIT license](LICENSE) covers the original Ductus code. These components
retain their own terms. Keep the notices and font metadata with redistributions.

## Hand geometry and environment lighting

- [MakeHuman](https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md)
  hm08 mesh, default rig and weights: **CC0 1.0**, bundled assets under
  section C. Ductus includes a processed hand and forearm, not the MakeHuman
  application. See [geometry and procedural texture provenance](assets/hand/LICENSE_CC0.md).
- [Studio Small 09](https://polyhaven.com/a/studio_small_09), Sergej Majboroda,
  via Poly Haven: 1K HDRI, [CC0 1.0](https://polyhaven.com/license).
  See [environment provenance](assets/env/LICENSE_CC0.md).

[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)

## Stroke fonts

The SVGs are from the [SVG Fonts collection](https://gitlab.com/oskay/svg-fonts).
Each includes its own metadata and credits.

### EMS

Created by Sheldon B. Michaels; SVG conversion by Windell H. Oskay.
Distributed under the [SIL Open Font License 1.1](assets/fonts/EMS/OFL.txt).
The bundled fonts, their source designs and designers are:

| SVG | Source design | Designer |
| --- | --- | --- |
| EMSAllure | Allura | Rob Leuschke, TypeSETit |
| EMSCasualHand | Covered By Your Grace | Kimberly Geswein |
| EMSDelight | Delius | Natalia Raices |
| EMSReadability | Source Sans Pro Light | Paul D. Hunt, Adobe |

Source font notices:

[Allura](https://raw.githubusercontent.com/google/fonts/main/ofl/allura/OFL.txt)

```text
Copyright 2010 The Allura Project Authors (https://github.com/googlefonts/allura)
```

[Covered By Your Grace](https://raw.githubusercontent.com/google/fonts/main/ofl/coveredbyyourgrace/OFL.txt)

```text
Copyright (c) 2010, Kimberly Geswein (kimberlygeswein.com)
```

[Delius](https://raw.githubusercontent.com/google/fonts/main/ofl/delius/OFL.txt)

```text
Copyright (c) 2010, 2011, Natalia Raices,
Copyright (c) 2011, Igino Marini. (www.ikern.com|mail@iginomarini.com),
with Reserved Font Names "Delia", "Delia Unicase", "Delius"
and "Delius Unicase".
```

[Source Sans Pro](https://raw.githubusercontent.com/adobe-fonts/source-sans/2.045R-ro/1.095R-it/LICENSE.txt)

```text
Copyright 2010-2018 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source'. All Rights Reserved. Source is a trademark of Adobe in the United States and/or other countries.
```

### Hershey

[Hershey Sans 1](assets/fonts/Hershey/HersheySans1.svg) and
[Hershey Script 1](assets/fonts/Hershey/HersheyScript1.svg) were converted
to SVG fonts by Windell H. Oskay. These fonts are **not** under the MIT or
SIL OFL license. The following terms are embedded in the SVGs:

```text
USE RESTRICTION:
    This distribution of the Hershey Fonts may be used by anyone for
    any purpose, commercial or otherwise, providing that:
        1. The following acknowledgements must be distributed with
            the font data:
            - The Hershey Fonts were originally created by Dr.
                A. V. Hershey while working at the U. S.
                National Bureau of Standards.
            - The format of the Font data in this distribution
                was originally created by
                    James Hurt
                    Cognition, Inc.
                    900 Technology Park Drive
                    Billerica, MA 01821
                    (mit-eddie!ci-dandelion!hurt)
        2. The font data in this distribution may be converted into
            any other format *EXCEPT* the format distributed by
            the U.S. NTIS where each point is described
            in eight bytes as "xxx yyy:", where xxx and yyy are
            the coordinate values as ASCII numbers.
```

## Bloodshot

[Bloodshot](https://github.com/anomalyco/bloodshot/tree/2d430d99d0ce8c589e4a0974941e642e71423b85)
is fetched separately for video rendering. The upstream license is reproduced
here for the renderer integration and the draw-ID decoding logic.

```text
MIT License

Copyright (c) 2026 Anomaly

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Python packages, the Blood toolchain and native build dependencies are not
bundled with Ductus. See their respective distributions for licensing.
