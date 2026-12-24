# Official OC-SORT, vendored as a test oracle

`ocsort.py`, `association.py` and `kalmanfilter.py` are **byte-identical** copies of
`trackers/ocsort_tracker/` from https://github.com/noahcao/OC_SORT at commit
`8462e7e729a93ccd3bd995c0a79a890336cb3a0b`, under that repository's MIT `LICENSE` (copied
here). `__init__.py` is ours and empty. Nothing else is modified. `tests/test_ocsort_parity.py`
runs this code side by side with `precision_track.tracking.OCSORT` on identical detections.

| File | sha256 |
|---|---|
| `ocsort.py` | `122cc1c27d3321eac0debdf3ba782b76d189e1ac878256b8291ffeb4314fa979` |
| `association.py` | `c009a78eaa1c35c1d61217506255051ba882a7b99f9505cdec64da474ff0fbd7` |
| `kalmanfilter.py` | `165a2d5243f2b874e37d3a3ae8112402f5c53ddfb6eb6e2cddda3311c3a2cded` |
| `LICENSE` | `e9d83751678cbaba6dfba902ea39215c423d93425e58f8450d6001f7261696f9` |

To check against upstream:

```bash
SHA=8462e7e729a93ccd3bd995c0a79a890336cb3a0b
for f in ocsort.py association.py kalmanfilter.py; do
  curl -fsSL https://raw.githubusercontent.com/noahcao/OC_SORT/$SHA/trackers/ocsort_tracker/$f | cmp - $f && echo "$f identical"
done
```

`kalmanfilter.py` imports `filterpy`, listed in `requirements/tests.txt`. If it is missing,
the parity test registers `tests/third_party/filterpy_fallback.py` in its place instead of
editing the vendored file.
