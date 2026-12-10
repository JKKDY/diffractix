/* Restore the sidebar and slide its active marker after instant navigation. */
(function () {
  var key = "diffractix-nav-open";
  var ready = false;
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  var menus = [
    {
      container: ".md-tabs__list",
      active: ".md-tabs__item--active > a",
      links: ".md-tabs__item > a",
      underline: true,
    },
    {
      container: ".md-sidebar--primary .md-sidebar__inner",
      active: "a.md-nav__link--active",
      links: "a.md-nav__link",
      underline: false,
    },
  ];

  function restoreSidebar() {
    var toggles = document.querySelectorAll(".md-sidebar--primary .md-nav__toggle");
    var saved = [];
    try {
      saved = JSON.parse(sessionStorage.getItem(key)) || [];
    } catch (error) {}

    function save() {
      var open = new Set(saved);
      toggles.forEach(function (toggle) {
        if (toggle.checked) open.add(toggle.id);
        else open.delete(toggle.id);
      });
      try {
        sessionStorage.setItem(key, JSON.stringify(Array.from(open)));
      } catch (error) {}
    }

    toggles.forEach(function (toggle) {
      if (saved.indexOf(toggle.id) !== -1) toggle.checked = true;
      toggle.onchange = save;
    });
    save();
  }

  function moveMarker(menu) {
    var container = document.querySelector(menu.container);
    var active = container && container.querySelector(menu.active);
    var previousHref = menu.href;
    menu.href = active && active.href;
    if (!active || !previousHref || previousHref === menu.href || reducedMotion.matches) return;

    var previous = Array.from(container.querySelectorAll(menu.links)).find(function (link) {
      return link.href === previousHref;
    });
    if (!previous) return;

    var target = menu.underline ? active.parentElement : active;
    var origin = menu.underline ? previous.parentElement : previous;
    var from = origin.getBoundingClientRect();
    var to = target.getBoundingClientRect();
    if (!from.width || !from.height || !to.width || !to.height) return;

    var bounds = container.getBoundingClientRect();
    var style = getComputedStyle(target);
    var thickness = menu.underline ? parseFloat(style.borderBottomWidth) : to.height;
    var marker = document.createElement(menu.underline ? "li" : "span");
    marker.className = "diffractix-menu-marker";
    marker.setAttribute("aria-hidden", "true");
    marker.style.left = to.left - bounds.left + "px";
    marker.style.top = to.bottom - bounds.top - thickness + "px";
    marker.style.width = to.width + "px";
    marker.style.height = thickness + "px";
    marker.style.backgroundColor = menu.underline ? style.borderBottomColor : style.backgroundColor;
    marker.style.borderRadius = menu.underline ? "0" : style.borderRadius;

    container.classList.add("has-moving-marker");
    target.classList.add("has-moving-marker");
    container.appendChild(marker);
    var rise = menu.underline ? from.bottom - to.bottom : from.top - to.top;
    var animation = marker.animate(
      [
        { transform: "translate(" + (from.left - to.left) + "px, " + rise + "px) scaleX(" + from.width / to.width + ")" },
        { transform: "none" },
      ],
      { duration: 220, easing: "cubic-bezier(0.16, 1, 0.3, 1)" },
    );
    function cleanUp() {
      marker.remove();
      container.classList.remove("has-moving-marker");
      target.classList.remove("has-moving-marker");
    }
    animation.onfinish = cleanUp;
    animation.oncancel = cleanUp;
  }

  function afterNavigation() {
    restoreSidebar();
    menus.forEach(moveMarker);
    ready = true;
  }

  if (typeof document$ !== "undefined") document$.subscribe(afterNavigation);
  if (!ready) afterNavigation();
})();
