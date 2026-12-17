---
layout: default
title: Blog
permalink: /blog/
---

# Blog

Everything I've written, newest first. Read counts come from GoatCounter.

<p class="blog-sort" role="group" aria-label="Sort posts">
  <button type="button" data-sort="date" aria-pressed="true">Most recent</button>
  <button type="button" data-sort="reads" aria-pressed="false" disabled>Most read</button>
</p>

<ul class="blog-list" id="blog-list">
{% for post in site.posts %}
  <li data-date="{{ post.date | date: '%s' }}" data-path="{{ post.url | relative_url }}">
    <a href="{{ post.url | relative_url }}">{{ post.title }}</a>
    <span class="blog-meta">{{ post.date | date: "%B %Y" }}<span class="blog-reads"></span></span>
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
  Promise.all(items.map(function (li) {
    var url = 'https://' + code + '.goatcounter.com/counter/' + encodeURIComponent(li.dataset.path) + '.json';
    return fetch(url).then(function (r) {
      if (r.status === 404) return 0;
      if (!r.ok) throw new Error(r.status);
      return r.json().then(function (d) { return parseInt(String(d.count).replace(/\D/g, ''), 10) || 0; });
    }).then(function (n) {
      li.dataset.reads = n;
      li.querySelector('.blog-reads').textContent = ' · ' + n + (n === 1 ? ' read' : ' reads');
    });
  })).then(function () {
    document.querySelector('.blog-sort [data-sort="reads"]').disabled = false;
  }).catch(function () { /* counts unavailable: keep date order only */ });
})();
</script>
