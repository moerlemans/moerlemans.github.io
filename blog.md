---
layout: default
title: Blog
permalink: /blog/
---

# Blog

Everything I've written.

<p class="blog-sort" role="group" aria-label="Sort posts">
  <button type="button" data-sort="date" aria-pressed="true">Most recent</button>
  <button type="button" data-sort="reads" aria-pressed="false" disabled>Most read</button>
</p>

<ul class="blog-list" id="blog-list">
{% for post in site.posts %}
  <li data-date="{{ post.date | date: '%s' }}" data-path="{{ post.url | relative_url }}">
    <a href="{{ post.url | relative_url }}">{{ post.title }}</a>
    <span class="blog-meta">{{ post.date | date: "%B %Y" }}</span>
  </li>
{% endfor %}
</ul>

<script>
(function () {
  var code = {{ site.goatcounter | jsonify }};
  var list = document.getElementById('blog-list');
  var items = Array.prototype.slice.call(list.children);
  var buttons = document.querySelectorAll('.blog-sort button');

  function sortBy(key) {
    items.slice().sort(function (a, b) {
      return (+b.dataset[key] || 0) - (+a.dataset[key] || 0) || b.dataset.date - a.dataset.date;
    }).forEach(function (li) { list.appendChild(li); });
    buttons.forEach(function (btn) { btn.setAttribute('aria-pressed', btn.dataset.sort === key); });
  }
  buttons.forEach(function (btn) {
    btn.addEventListener('click', function () { sortBy(btn.dataset.sort); });
  });

  if (!code || !window.fetch) return;
  // GoatCounter public counter API; needs "Allow adding visitor counts on your website"
  // enabled in the GoatCounter site settings. A 404 means no views yet.
  // A post that fails (e.g. no views yet) counts as 0; sorting by reads is enabled
  // as soon as at least one count loads.
  var loaded = 0;
  Promise.all(items.map(function (li) {
    var url = 'https://' + code + '.goatcounter.com/counter/' + encodeURIComponent(li.dataset.path) + '.json';
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).then(function (d) {
      li.dataset.reads = parseInt(String(d.count).replace(/\D/g, ''), 10) || 0;
      loaded++;
    }).catch(function () { li.dataset.reads = 0; });
  })).then(function () {
    if (loaded) document.querySelector('.blog-sort [data-sort="reads"]').disabled = false;
  });
})();
</script>
