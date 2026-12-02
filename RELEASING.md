# Releasing and archiving on Zenodo

Every published GitHub release of this repository is archived on Zenodo,
which mints a DOI for it. Zenodo archives the source of the release tag (not
the git history) and takes its metadata from `.zenodo.json`. When that file
exists Zenodo ignores `CITATION.cff`, which GitHub still uses for "Cite this
repository", so keep authors, license and keywords the same in both.

## One-time setup

This needs an owner of the `frohlich-lab` GitHub organization.

1. Sign in to [zenodo.org](https://zenodo.org) with GitHub, or link GitHub to
   an existing Zenodo account under *Account → Linked accounts*.
2. When GitHub asks you to authorize Zenodo, click *Grant* next to
   `frohlich-lab`. If you missed it, approve Zenodo in the organization's
   *Settings → Third-party Access → OAuth application policy*.
3. On Zenodo, open *GitHub* from the account menu, click *Sync now* and
   switch `frohlich-lab/DeepMechanisticModels` on. This adds a webhook to
   the repository. Nothing is archived until the next release.

## Each release

1. Merge everything that belongs in the release into `main`. Only files in
   the release are archived, and a Zenodo record cannot be withdrawn
   quietly, so check that the release contains no data that may not be
   redistributed: Challenge data, including processed values printed in
   notebook outputs, or licensed annotations such as OncoKB's.
2. In `CITATION.cff`, set `version` (the tag without the `v`) and
   `date-released`, and commit to `main`.
3. Publish a GitHub release (not a draft) from `main` with a new tag such as
   `v1.0.0`. Zenodo takes the tag as the version. A tag on its own does not
   trigger archiving.
4. After a few minutes the record appears on Zenodo's GitHub page. If the
   release failed, the error is shown there; fix `.zenodo.json` and publish
   a new release.
5. The record has two DOIs. The *version DOI* identifies this release; cite
   it in the paper's key resources table. The *concept DOI* stands for all
   versions and resolves to the latest; put it in `CITATION.cff` (`doi:`)
   and the README.

Once the article is published, replace the preprint in
`related_identifiers` of `.zenodo.json` with the article DOI
(`"resource_type": "publication-article"`) and update `preferred-citation`
in `CITATION.cff`. Then publish a new release, or edit the existing record's
metadata on Zenodo. The concept DOI stays the same.
