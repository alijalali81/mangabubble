# Data directory (not redistributed)

The manga pages and annotations used by this project are third-party material
distributed under a creative license. They are intentionally excluded from Git
through the rules in the repository's `.gitignore`; only this README is tracked.

Place a licensed copy of the dataset here with the following expected layout:

```text
data/
├── README.md
├── annotations/
│   └── RisingGirl.xml
└── images/
    └── RisingGirl/
        ├── 000.jpg
        ├── 001.jpg
        └── ...
```

- Annotation XML files contain `<pages>` with one `<page>` per image and
  `<onomatopoeia>` elements whose `x0,y0,...` attributes define polygons.
- Images are expected as zero-padded three-digit JPEG filenames matching the
  page `index` attribute (`{index:03d}.jpg`).
- The exploratory notebooks in `code/` have had their outputs removed so that
  embedded page renderings are not redistributed either.

Do not remove the `data/*` ignore rule unless you have confirmed that the
dataset license permits redistribution.
