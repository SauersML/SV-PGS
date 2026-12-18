# Can published numbers about other traits replace learning the law of the effects?

<!-- version -->
*Made with ddc6839d (2026-12-17). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Not as a fixed law. With 5 % or 1 % cases and one record in 100 acting, its scores are worse than no score at all in all four traits (r2 .069 and .007, the true law .414 and .135); in traits drawn from the same published numbers it comes within .004 of the true law on average. Two to four traits of each kind, so only the large differences count.

The law is taken from papers about other traits, and the trait itself gives only its total variance: the number of acting variants with its spread over traits, a power of -.5 over frequency, the enrichments of conserved places and coding sequence. Every law is then used for exact posterior means, so nothing here comes from the package's fit. 10,000 people, 10,000 records, 18 made-up traits.

| scenario | traits | true law | published law | true shape, nothing known about the records |
|---|---|---|---|---|
| `cases5`: 5 % cases, 1 in 100 records acts | 2 | .414 | **.069** | .371 |
| `cases1`: 1 % cases, 1 in 100 acts | 2 | .135 | **.007** | .050 |
| `measured`: 1 in 100 acts | 4 | .767 | .722 | .754 |
| `weak`: 1 in 100 acts | 2 | .589 | .583 | .538 |
| `disease`: 5 % cases, published numbers | 2 | .398 | .394 | .426 |
| `published`: measured, published numbers | 2 | .759 | .756 | .735 |
| `faint`: the same, weaker | 2 | .619 | .621 | .621 |

- `lost` in `fits.tsv` is the squared error about the genetic value less that of no score, over the trait's variance; above 0 a score does harm. It is above 0 for the published law in the four traits of `cases5` and `cases1`, in one of the two of `disease` (there for the true law too), and in both traits with nothing to find (.006 with 5 % cases, .0002 measured).
- **The cause isn't known. There are two candidates, and nothing here separates them.**
  - *The number of acting records.* The published numbers say about 1 record in 700 for a measured trait and fewer for a disease. `disease` has 5 % cases as well, but that number is right there, and the law is only .004 below the true one on average.
  - *0 and 1 treated as measurements.* A rare record with a few cases among its carriers then looks far stronger than it is, and a law with few, large effects believes it. For this speaks that the law does harm at 5 % cases where there is nothing to find, so no number of acting records to get wrong; and that `measured` has the same wrong number and loses .045 but does no harm. The true laws of `cases5` and `cases1` have more and smaller effects, which may protect them.
  - The same laws with the exact yes/no likelihood (`benchmarks/averages/yes_no.py`) would decide it. Not run.
- **What follows:** published numbers can be the middle of a prior with a spread, not a law that is held fixed, as long as yes/no traits are treated as measured ones. With their own likelihood this is open.

## What it doesn't show

- The last three scenarios were drawn from these same numbers. A good score there shows only that the total variance was found.
- A yes/no trait is treated as a measured one with the values 0 and 1.
- This is the law's first version, with a factor of 9 for structural variants and each annotation's factor worked out by itself. `known_law.py` has since dropped the one and solves the others together. That version has not been run.

## Again

The rows were made at the commit in `fits.tsv` with the first version of `known_law.py` laid over it. 53415ffb holds both. On a cohort of `law_test` with 10,000 people and 10,000 records (16 cores):

    python -m benchmarks.prior_study.known_law COHORT OUT TRAIT ... --arms known middle plain
    python -m benchmarks.law_test test COHORT TABLE.tsv TRAIT=LAW.npz ...
