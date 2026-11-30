# Sprint 01: Finding Similar Words

How does the choice of metric affect which words count as nearest neighbors?
I compare cosine similarity and Euclidean distance using the first 50,000 words
in GloVe 6B. Each word is represented by a 100-dimensional vector.

## Part 1: Vector operations in NumPy

I implemented L1, L2, and infinity norms, cosine distance, and pairwise
Euclidean distances in [vectors.py](../../src/mathml/vectors.py).
The pairwise implementation computes distances between all pairs of rows
in two matrices without Python loops.

The [tests](../../tests/test_vectors.py) passed. They compare the results
with `numpy.linalg.norm` and `scipy.spatial.distance.cdist`.

For the benchmark, I used two sets of 1,000 vectors with 100 dimensions each.
This gives 1,000,000 pairwise Euclidean distances.

| Implementation | Time |
|---|---:|
| Nested Python loops | 2.9216 s |
| Vectorized NumPy implementation | 0.0213 s |

The vectorized implementation was about 137 times faster in this run.
See the [benchmark notebook](01_vectors.ipynb).

## Part 2: Nearest neighbors

For each query word, I found the five nearest neighbors among the other
49,999 words. The table lists the closest neighbor first. Cosine similarity
is ranked from highest to lowest; Euclidean distance is ranked from lowest
to highest using the original, unnormalized vectors.

| Query | Top 5 by cosine similarity | Top 5 by Euclidean distance |
|---|---|---|
| `king` | prince, queen, son, brother, monarch | prince, queen, monarch, brother, uncle |
| `phone` | telephone, cellphone, phones, mobile, mail | telephone, cellphone, phones, mobile, telephones |
| `snow` | rain, snowfall, weather, winter, mountain | rain, icy, fog, snowfall, frost |
| `table` | tables, place, bottom, room, side | tables, place, bottom, instead, stands |
| `kitchen` | bathroom, dining, room, bedroom, cooking | bathroom, dining, room, kitchens, bedroom |
| `music` | musical, songs, dance, pop, recording | musical, dance, songs, pop, recording |
| `river` | rivers, creek, lake, valley, danube | rivers, creek, lake, danube, valley |
| `doctor` | physician, nurse, dr., doctors, patient | physician, nurse, patient, dentist, dr. |
| `city` | town, cities, where, area, downtown | town, cities, where, area, downtown |
| `book` | books, novel, published, story, author | books, novel, wrote, essay, author |

Both metrics returned the same first neighbor for all 10 queries. For 7 of
the 10, at least one word in the top five changed. For `music` and `river`,
only the order changed. For `city`, all five neighbors appeared in the same order.

### Why normalization matters

For `king`, cosine similarity ranks `son` (0.702) above `uncle` (0.661):
the vector for `son` points in a direction closer to that of `king`.
Their lengths differ: `king` has an L2 norm of 6.118, `son` 6.067, and
`uncle` 4.889. With those original lengths, `uncle` is slightly closer
to `king` by Euclidean distance: 4.669 versus 4.703 for `son`.

L2 normalization scales each vector to length 1 while preserving its direction.
For unit vectors, squared Euclidean distance equals `2 × (1 − cosine similarity)`.
A higher cosine similarity therefore always means a smaller Euclidean distance:
after normalization, the two metrics give the same ranking, apart from ties.

The [nearest-neighbor notebook](02_neighbours.ipynb) includes the search code
and a closer look at five queries: `king`, `phone`, `snow`, `table`, and `kitchen`.

## 4. NumPy vs. FAISS

I compared my NumPy search with FAISS `IndexFlatIP` on the same normalized vectors. For `king`, both methods returned the same ten neighbors in the same order, starting with `prince`, `queen`, and `son`.

| Method | Median time per top-10 query |
| --- | ---: |
| NumPy (full sort with `argsort`) | 2.450 ms |
| FAISS (`IndexFlatIP`, CPU) | 0.537 ms |

I timed ten query words individually, with 20 repetitions per word and 200 measurements per method. The timings exclude data loading, normalization, and index construction. In this benchmark, FAISS was **4.57 times faster** than NumPy implementation.