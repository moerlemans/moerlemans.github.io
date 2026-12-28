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
{% assign published_posts = site.posts | where_exp: "p", "p.draft != true" %}
{% for post in published_posts %}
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

  var DAY = 864e5;
  // Rolling windows, computed in the reader's browser so they never go stale.
  function group(li) {
    var age = (Date.now() - li.dataset.date * 1000) / DAY;
    return age <= 7 ? 'Past week' : age <= 31 ? 'Past month' : age <= 365 ? 'Past year' : 'Older';
  }
  function label(n) {
    var steps = [[1000, '1,000+'], [500, '500+'], [200, '200+'], [100, '100+']];
    for (var i = 0; i < steps.length; i++) if (n >= steps[i][0]) return 'Read by ' + steps[i][1] + ' people';
    return n >= 2 ? 'Read by multiple people' : '';
  }

  function sortBy(key) {
    Array.prototype.slice.call(list.querySelectorAll('.blog-group')).forEach(function (h) { h.remove(); });
    var last = null;
    items.slice().sort(function (a, b) {
      return (+b.dataset[key] || 0) - (+a.dataset[key] || 0) || b.dataset.date - a.dataset.date;
    }).forEach(function (li) {
      if (key === 'date' && group(li) !== last) {
        last = group(li);
        var h = document.createElement('li');
        h.className = 'blog-group';
        h.textContent = last;
        list.appendChild(h);
      }
      list.appendChild(li);
    });
    buttons.forEach(function (btn) { btn.setAttribute('aria-pressed', btn.dataset.sort === key); });
  }
  buttons.forEach(function (btn) {
    btn.addEventListener('click', function () { sortBy(btn.dataset.sort); });
  });
  sortBy('date');

  if (!code || !window.fetch) return;
  // GoatCounter public counter API; needs "Allow adding visitor counts on your website"
  // enabled (and saved) in the GoatCounter site settings.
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
      var text = label(+li.dataset.reads);
      if (text) li.querySelector('.blog-reads').textContent = ' · ' + text;
      loaded++;
    }).catch(function () { li.dataset.reads = 0; });
  })).then(function () {
    if (loaded) document.querySelector('.blog-sort [data-sort="reads"]').disabled = false;
  });
})();
</script>
