# まいどぅー

[Nuo Xu’s personal site](https://normxu.github.io/) · [About](https://normxu.github.io/about/) · [Feed](https://normxu.github.io/feed.xml)

## Preview

With Ruby and Bundler installed, run `bundle install`, then `bundle exec jekyll serve`.
Open <http://localhost:4000/>. Run `bundle exec jekyll build` for a static build in `_site/`.

## Editing

- Edit the introduction in `index.html`, the biography in `about.html`, the timeline in `_data/experience.yml`, and publications in `_data/works.yml`. Omit the end year for an ongoing role.
- Add Markdown posts to `_posts/` with a date-prefixed filename, `layout: post`, title, and tags. Set `toc: true` to include a table of contents.
- Add a page under `tag/` for each new topic. Store illustrations in `assets/images/`.
- Add a 15:7 WebP to `assets/images/covers/` and set `cover` in the post front matter to its filename without the extension. The same illustration appears in the thumbnail, homepage preview and article header. Keep the subject centered for responsive cropping.
- Shared templates live in `_layouts/` and `_includes/`. Styles and interactions live in `assets/site.css` and `assets/site.js`.
- The local KaTeX distribution uses only WOFF2 fonts. Keep its CSS font references in sync when upgrading.

The GitHub Actions workflow deploys the main branch to gh-pages.

## Experience artwork

The About page uses the [LongCat team icon](https://github.com/meituan-longcat), [Kimi icon](https://github.com/MoonshotAI/Kimi-VL/blob/main/figures/logo.png), [DataGrand wordmark](https://www.datagrand.com/brand/), and the [Johns Hopkins shield](https://brand.jhu.edu/visual-identity/primary-logo/shield-mark/) from the [university logo](https://en.wikipedia.org/wiki/File:Johns_Hopkins_University_logo.svg).
