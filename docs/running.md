# Running it

## Memory and disk

`sv-pgs fit ... --check` reads the files, says whom the fit would learn from and how much memory it needs and finds, and stops. The fit says
the same before it begins, and ends at once where the machine is too small. Memory doesn't grow with the number of traits: a finished one waits on
the disk. Files that the fit has open show up in its memory on top of that number, up to 3 GB with 5 million variants. The system
drops them when memory is short.

While it runs, the fit keeps a small copy of the genotypes it uses, in memory if one trait has room beside it. Otherwise the fit reads it from a file in the result's folder,
which takes about a tenth longer and far less memory. The first line that `--check` says about memory tells which of the two it is on this machine and how large the copy is. A fit
that goes on on another machine chooses anew, with the same result.

A copy in memory is written once to the result's disk too, so that a fit that was stopped has it back at once. Where that disk has no room for it, the fit goes on without, and after
a stop reads the store again. A fit that needs the file and finds no room for it says so before it begins.

The result's folder belongs on a disk. If it lies in memory, as on a RAM disk, all that the fit writes there takes memory as well. The fit counts that, and `--check` says how much less it
would take with the folder on a disk.

## Stopping and going on

Every command can be stopped at any time, also by a full disk or a power cut. **Run the same command again and it goes on** from what is finished:
`import` after the last piece of a file, `fit` after the last finished trait and from the last saved state of the others. What is finished lies in a folder whose name begins with a dot and ends in `.work`, for `import` beside the store and for `fit` in the
result's folder. It goes when the output is finished; to begin from the start, delete it.

`fit` learns twice, first without the people held out and then from everybody ([why](files.md#the-result-sv-pgs-fit-store-people-result)). The first model and its accuracy are in the result's folder before
the second fit begins, so a stop there doesn't cost them. On a machine that can be taken away, such as a spot machine, the store and the result have to lie on a disk that stays: what is on the machine's own
disk is lost with it.

A finished output is never overwritten. Choose another name, or delete it first.

## What a run says

The screen shows how far the run is, with the time since it began. `log.txt` in the result's folder has everything, with times and memory. With several traits, each finished one
is followed by how long the others will take at that pace.

## Graphics cards

The commands find NVIDIA cards by themselves, if the package was installed with its extra `gpu`. A card needs only NVIDIA's driver, best version 575 or later; CUDA comes
with the install. `--check` and the fit's first lines say which part runs on the cards and which on the processors. Part of every fit runs on the processors, also with a card.

- **Yes/no traits** use every card there is: side by side on one card, and one after the other on several, which each hold a part of the genotypes.
- **Measured traits** use the cards from 15 traits, 30,000 people and 100,000 variants on, if the program may use no more than 16 processors and every card is large enough for its share of the
  genotypes and for 15 traits at once. Everything else is fitted on the processors, because a card wasn't measured to be as fast there. The same traits on the same kind of machine with as many
  processors always go the same way, and `--check` and the fit's first lines say which it is and why. So give a fit that was stopped as many processors as it began with: otherwise the traits still to
  do can go the other way. If other programs have taken some of a card's memory, fewer traits learn at once; if there is no room for one, the
  fit says so and ends.

In the one comparison so far, 15 measured traits of 30,000 people and 100,000 variants took 252 s on one card (NVIDIA A40) with a slower way of drawing than today's, and 188 and 378 s in two runs on 16 processors. The scores were as good.

To use only some of the cards, name them, as in `CUDA_VISIBLE_DEVICES=0`; with nothing after the `=`, the work runs on the processors. If a card can't be used, the
log says why and what the work runs on instead; if you named it, the command ends.

## What each variant does to genes

A fit finds out by itself what each variant does to genes, such as a copy lost or gained by a structural variant, which promoters and enhancers it meets, and how well
the gene tolerates a loss. It then learns whether that goes with larger effects. The table of genes comes with the package, so there is nothing to fetch. It is for the genome
build GRCh38 (hg38). The import recognises the build from the positions of common SNVs. Files with too few of them can't tell:
state it there with `sv-pgs import --build GRCh38`. Without a known build the fit goes without these columns, which the screen says; the scores work all the same.

`sv-pgs annotate STORE TABLES` before the fit adds more: how conserved the changed bases are. `TABLES` is a folder with the public tables that `sv-pgs annotate --help` lists with their addresses, versions and terms, all for genome build hg38. The largest has
9.6 GB. A store of another build is refused, because its reference bases differ. [What the columns mean](formats.md#what-each-variant-does).
`genes.tsv.gz` in the store lists the genes that each variant changes.
