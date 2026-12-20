# Research Blog

Write in `_drafts/first-post.md`. Replace the title, add optional tags
(e.g. `tags: ["RLVR", "Data Synthesis"]`), and write below the closing
`---`. Set `featured: true` to include the post among the three most recent
featured entries on the homepage.

Preview with `bash run_server.sh --drafts` and open `/blog/`. Drafts are
excluded from normal builds, but pushing them to a public repo exposes
their source.

Use `##` for sections, fenced code blocks with a language, `$x$` for inline
math and `$$...$$` on a separate paragraph for display math. For an
automatic table of contents, place this before your first section:

~~~markdown
* Contents
{:toc}
~~~

To publish, move the draft to `_posts/YYYY-MM-DD-your-slug.md` (create
`_posts` if necessary). Use the publication date in Shanghai time.
Check `/blog/your-slug/` without `--drafts` before pushing. Keep the slug
stable even when revising the title.
