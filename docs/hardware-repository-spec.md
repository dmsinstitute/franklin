# PhysIDE Hardware Repository (HWR) specification

HWR v0.1 describes how an independent host publishes a catalog of hardware designs. A static host can serve the catalog, previews, guides, and downloads over HTTPS. Each design archive uses the [Franklin Device Package format](./device-package-spec.md).

## Start a repository

1. Download and extract the [HWR starter](https://physide.org/static/designs/hwr-starter.zip). It contains a working catalog with one example design.
2. Export your design as a `.fdev.zip` in Franklin Studio using **File → Publish device package**. Download the archive, review its contents for publication, and include any applicable license notices.
3. Compute the archive digest with `sha256sum your-design.fdev.zip` or `shasum -a 256 your-design.fdev.zip`. Store the exact downloadable bytes at `packages/<sha256>.fdev.zip`.
4. Copy a preview and the package's `manufacturing/traveler.md` into your site, then add the design to `index.json`. Use the CAD-generated guide when available. Describe any physical testing separately from the CAD results.
5. Upload the directory to your static host. Open the page over HTTP or HTTPS so the browser can fetch its JSON index. To test it locally, run `python -m http.server 8000` in the extracted directory and visit `http://localhost:8000/`.

The starter works under a URL subdirectory. Keep the directory layout or update the relative links in the index. The public PhysIDE listing is an example, and each host chooses its own submission and review policies.

## Catalog index

Serve a UTF-8 JSON object as `index.json` alongside the repository page with media type `application/json`. It has three fields.

| Field | Type | Meaning |
| --- | --- | --- |
| `schema` | string | `physide.hwr.v0.1` |
| `title` | string | Public repository name |
| `designs` | array | Design entries in display order. An empty array is valid. |

Each entry represents one published revision of a design. These fields are required unless marked optional.

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Stable slug unique within the repository, using lowercase letters, digits, and single hyphens between words |
| `title` | string | Design name |
| `summary` | string | Short description |
| `version` | string | Published package version |
| `preview` | object | Image `url` and descriptive `alt` text |
| `package` | object | Archive `url`, exact byte count `bytes` as a positive integer, and lowercase 64-character hex digest `sha256` |
| `physical_validation` | boolean | Value from `device-manifest.json` at `evidence.physical_validation` |
| `author` | string, optional | Public display name, handle, or address the author approved for publication |
| `page_url` | string, optional | Human-readable design page |
| `assembly_guide_url` | string, optional | Assembly guide for this revision |

Resolve relative links against the URL of `index.json`. Absolute HTTPS links are also valid. Serve previews with their image media type, guides as Markdown or HTML, and archives as `application/vnd.franklin.device+zip` or `application/zip`. If a separate origin consumes the index from a browser, configure CORS on the index host for that origin. The starter uses the same origin by default.

The [live index](./index.json) is a complete example. Readers can ignore fields they do not recognize and report an unsupported schema version.

## Integrity and updates

- The catalog's `package.sha256` covers the **downloadable ZIP bytes**. The archive's internal `package_sha256` covers its canonical manifest and commits to each file in it. Verify the download digest and byte count before import, then validate the archive against its own manifest.
- Publish the archive and its assets before updating the index. When package bytes change, compute a new digest and publish the new archive at a new URL. Use ordinary revalidation or a short cache life for `index.json`. Content-addressed archives can be cached for longer.
- Keep license and evidence details in the package manifest. A preview, assembly guide, or successful CAD check provides no physical test evidence. If `physical_validation` is true, include the supporting measurements and test evidence with the design.
- Publish only files you have permission to share. Review the archive, previews, and author fields for private information. Use plain text for catalog fields and treat downloaded archives as untrusted during validation and extraction.
