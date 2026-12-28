---
layout: default
title: Drafts
permalink: /drafts/
sitemap: false
noindex: true
---

# Drafts

Unpublished posts.

{% assign draft_posts = site.posts | where: "draft", true %}
{% assign draft_pages = site.pages | where_exp: "p", "p.url contains '/drafts/'" | where_exp: "p", "p.url != '/drafts/'" %}
<ul class="blog-list">
{% for d in draft_pages %}
  <li><a href="{{ d.url | relative_url }}">{{ d.title }}</a><span class="blog-meta">{{ d.url }}</span></li>
{% endfor %}
{% for d in draft_posts %}
  <li><a href="{{ d.url | relative_url }}">{{ d.title }}</a><span class="blog-meta">{{ d.url }}</span></li>
{% endfor %}
</ul>
