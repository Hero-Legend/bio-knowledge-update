# Public Release Checklist

Use this checklist before creating or updating the public GitHub repository.

## Already Excluded From This Release Directory

- manuscript drafts and submission files
- raw and processed datasets
- experiment outputs, logs, prediction files, and checkpoints
- recovered conversation logs and private notes
- temporary remote scripts and machine-specific paths
- credentials, tokens, API keys, and server details

## Before Publishing

- Choose a repository name.
- Choose and add a license.
- Decide whether to add citation metadata after the manuscript or preprint is public.
- Run the sensitive-content scan again after any new file is added.
- Review `README.md` and `DATA.md` for claims that should match the final paper wording.
- Confirm that `git status --short` contains only files intended for public release.

## Suggested Sensitive-Content Scan

From the repository root:

```powershell
$secretPatterns = @(
  'sk-[A-Za-z0-9_-]{20,}',
  '(api[_-]?key|token|secret|password)\s*[:=]\s*["''][^"'']{16,}["'']'
)
$privatePathPatterns = @(
  '/' + 'gz-fs',
  '\\' + 'gz-fs',
  '(?<![A-Za-z])C:' + '\\Users\\',
  '(?<![A-Za-z])E:' + '\\',
  '(?<![A-Za-z])F:' + '\\Bio'
)
Get-ChildItem -Recurse -File | Select-String -Pattern $secretPatterns -CaseSensitive:$false
Get-ChildItem -Recurse -File | Select-String -Pattern $privatePathPatterns
```

The scan should return no matches before publication.
