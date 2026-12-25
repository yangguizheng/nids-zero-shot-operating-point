# Public release manifest

This directory is a sanitized source-and-results package prepared for GitHub and Zenodo.

## Included

- Public research scripts for preparation, training, evaluation, stress tests, verification, and figure generation
- The experiment protocol and verified SHA-256 script manifest
- Compact result CSV/JSON files and standalone PDF/PNG figures
- Dependency, citation, license, and data placement metadata

## Excluded

- Raw datasets and downloaded archives
- Generated model pools and large intermediate caches
- Manuscripts, submission materials, personal metadata, and institutional contact details
- Internal project records, local execution metadata, credentials, and private environment paths
- Git history and repository metadata

## Validation performed

- Python source compilation check
- Text scan for local paths, server addresses, credentials, identity strings, and internal workflow records
- Source and figure path consistency check
- Archive created without Git metadata
