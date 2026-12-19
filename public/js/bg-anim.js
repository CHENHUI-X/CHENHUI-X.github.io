(function () {
  'use strict';

  // 防止 Swup SPA 导航重新执行本脚本
  if (window.__bgAnimInited) return;
  window.__bgAnimInited = true;

  // 仅使用站内本地天空图：不再请求第三方随机壁纸 API，也不依赖外部图片缓存。
  // 旧版曾把外链壁纸写入 localStorage，这里顺手清理，避免离线/隐私残留。
  var LEGACY_KEYS = ['hermes_wallpaper_url', 'hermes_wallpaper_time'];
  function clearLegacyCache() {
    for (var i = 0; i < LEGACY_KEYS.length; i++) {
      try { localStorage.removeItem(LEGACY_KEYS[i]); } catch (_) {}
    }
  }

  var IMG_INTERVAL = 60 * 1000;  // 1 分钟切换一次
  var IMG_FADE     = 1600;       // 交叉淡入时长（ms）
  var IMG_OPACITY  = 0.10;       // 淡化到纸纹级别：保留氛围，不干扰编辑感阅读

  // 桌面端用大幅页眉天空；窄屏/触摸/低功耗用 26KB 小图，省流量也省解码。
  var SKY_DESKTOP = ['/images/dome.webp', '/images/sky-small.webp'];
  var SKY_COMPACT = ['/images/dome-small.webp', '/images/sky-small.webp'];

  function init() {
    var container = document.getElementById('bg-shapes');
    if (!container) return;

    clearLegacyCache();

    var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var saveData = navigator.connection && navigator.connection.saveData === true;
    var lowPower = window.__lowPower === true;
    var compact = window.matchMedia('(max-width: 768px)').matches
      || window.matchMedia('(pointer: coarse)').matches;
    var wallpapers = (lowPower || compact) ? SKY_COMPACT : SKY_DESKTOP;

    // 静态/省流：只渲染一张图，不建第二层、不建定时器。
    var canRotate = !reduce && !saveData && !lowPower && wallpapers.length > 1;
    var instantFirst = reduce || lowPower || saveData;
    var layers = [];
    var layerCount = canRotate ? 2 : 1;

    var gradEl = document.getElementById('bg-gradient-layer');
    for (var i = 0; i < layerCount; i++) {
      var layer = document.createElement('div');
      layer.className = 'bg-wallpaper';
      layer.setAttribute('aria-hidden', 'true');
      layer.style.cssText = [
        'position:absolute', 'inset:0',
        'background-size:cover', 'background-position:center center',
        'opacity:0', 'pointer-events:none',
        instantFirst ? 'transition:none' : 'transition:opacity ' + IMG_FADE + 'ms ease',
      ].join(';');
      container.insertBefore(layer, gradEl ? gradEl.nextSibling : container.firstChild);
      layers.push(layer);
    }

    var currentIndex = 0;
    var activeSlot = 0;

    function reveal(layer, url, instant, onShown) {
      var img = new Image();
      img.decoding = 'async';
      img.onload = function () {
        var show = function () {
          layer.style.backgroundImage = 'url("' + url + '")';
          if (instant || reduce) {
            layer.style.opacity = String(IMG_OPACITY);
            if (onShown) onShown();
            return;
          }
          layer.style.willChange = 'opacity';
          requestAnimationFrame(function () {
            layer.style.opacity = String(IMG_OPACITY);
            setTimeout(function () { layer.style.willChange = 'auto'; }, IMG_FADE + 60);
            if (onShown) onShown();
          });
        };
        if (typeof img.decode === 'function') {
          img.decode().then(show, show);
        } else {
          show();
        }
      };
      img.onerror = function () {};
      img.src = url;
    }

    reveal(layers[0], wallpapers[0], instantFirst);
    if (!canRotate) return;

    var timer = null;
    var prefetchTimer = null;
    var prefetched = false;
    function schedule() {
      clearTimeout(timer);
      clearTimeout(prefetchTimer);
      if (document.hidden) return;
      // 第二张图只在首次切换前预热，给弱网留出 30 秒，避免和首屏图文争用带宽。
      if (!prefetched) {
        prefetchTimer = setTimeout(function () {
          var pre = new Image();
          pre.fetchPriority = 'low';
          pre.src = wallpapers[1];
          prefetched = true;
        }, IMG_INTERVAL / 2);
      }
      timer = setTimeout(switchWallpaper, IMG_INTERVAL);
    }

    function switchWallpaper() {
      if (document.hidden) return;
      currentIndex = (currentIndex + 1) % wallpapers.length;
      var nextSlot = 1 - activeSlot;
      var nextLayer = layers[nextSlot];
      var outgoing = layers[activeSlot];
      var url = wallpapers[currentIndex];
      reveal(nextLayer, url, false, function () {
        outgoing.style.opacity = '0';
        activeSlot = nextSlot;
        schedule();
      });
      // 若图片加载失败，reveal 不会回调，仍要保证下一次调度
      clearTimeout(timer);
      timer = setTimeout(function () {
        if (activeSlot !== nextSlot) schedule();
      }, 8000);
    }

    // 标签页隐藏时停表，回到前台重新计时，不补切。
    document.addEventListener('visibilitychange', schedule);

    schedule();
  }

  // 首屏与 LCP 完成后再调度天空背景层，0ms 阻塞 FCP/LCP
  var scheduleBoot = function () {
    if (window.requestIdleCallback) {
      requestIdleCallback(init, { timeout: 1200 });
    } else {
      setTimeout(init, 600);
    }
  };
  if (document.readyState === 'complete') {
    scheduleBoot();
  } else {
    window.addEventListener('load', scheduleBoot, { once: true });
  }
})();
