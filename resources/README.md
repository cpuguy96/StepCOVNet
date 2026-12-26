# Brand & Media Resources (`resources/`)

Canonical brand marks, app icons, architecture diagram, and demo media shared across GitHub, desktop installers, and [stepcov.net](https://stepcov.net).

| File | Role |
| --- | --- |
| [`logo.svg`](logo.svg) / [`logo_light.svg`](logo_light.svg) | Primary StepCOVNet brand marks for dark and light themes (used in root [README.md](../README.md)) |
| [`logo_tile.svg`](logo_tile.svg) | Square emblem tile source used to render app icons |
| [`favicon.svg`](favicon.svg) | Vector browser favicon (mirrored to `web/public/favicon.svg`) |
| [`icon.png`](icon.png) / [`icon.ico`](icon.ico) | Desktop app window & installer icons (`.ico` mirrored to `web/public/favicon.ico`) |
| [`apple-touch-icon.png`](apple-touch-icon.png) | 180×180 iOS/iPadOS touch icon (mirrored to `web/public/apple-touch-icon.png`) |
| [`og-image.png`](og-image.png) | 1200×630 Open Graph / social preview card (mirrored to `web/public/og-image.png`) |
| [`architecture.svg`](architecture.svg) | End-to-end system architecture diagram (used in root README and mirrored to `web/public/paper/architecture.svg`) |
| [`header_example.gif`](header_example.gif) | Animated StepMania chart preview banner for root README |

## Website Sync

[`web/scripts/sync-repo-assets.mjs`](../web/scripts/sync-repo-assets.mjs) copies `architecture.svg`, `favicon.svg`, `icon.ico`, `apple-touch-icon.png`, and `og-image.png` into `web/public/` on every web build, and Cloudflare Workers Builds automatically redeploys [stepcov.net](https://stepcov.net) when `resources/**` changes on `master`.
