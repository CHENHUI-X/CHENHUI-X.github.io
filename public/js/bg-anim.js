(function () {
  'use strict';

  // 防止 Swup SPA 导航重新执行本脚本
  if (window.__bgAnimInited) return;
  window.__bgAnimInited = true;

  // ── 壁纸缓存键 ──────────────────────────────────────────────
  var CACHE_KEY  = 'hermes_wallpaper_url';
  var TIME_KEY   = 'hermes_wallpaper_time';

  // ── 配置 ────────────────────────────────────────────────────
  var IMG_INTERVAL = 60 * 1000;     // 1 分钟切换一次
  var PRELOAD_LEAD = 5 * 1000;      // 提前 5 秒预加载下一张
  var IMG_FADE     = 2000;          // 淡入淡出时长（ms）
  var IMG_OPACITY  = 0.10;          // 淡化到纸纹级别：保留氛围，不干扰编辑感阅读

  // ── 缓存读写 ─────────────────────────────────────────────
  function getCached() {
    var url, time;
    try { url  = localStorage.getItem(CACHE_KEY); } catch (_) {}
    try { time = parseInt(localStorage.getItem(TIME_KEY), 10) || 0; } catch (_) { time = 0; }
    return { url: url, time: time };
  }

  function saveCache(url) {
    try { localStorage.setItem(CACHE_KEY, url); } catch (_) {}
    try { localStorage.setItem(TIME_KEY, String(Date.now())); } catch (_) {}
  }

  var localSky;
  var skyIndex = 0;

  // ── 壁纸 API 请求 ─────────────────────────────────────────
  function fetchWallpaper(callback) {
    if (localSky) {
      callback(localSky[skyIndex]);
      skyIndex = 1 - skyIndex;
      return;
    }
    var landscape = window.innerWidth >= window.innerHeight;
    var primary = landscape
      ? 'https://api.yppp.net/pc.php?return=json'
      : 'https://api.yppp.net/pe.php?return=json';
    var fallback = 'https://api.horosama.com/random.php?type=pc&format=json';

    var controller = new AbortController();
    var timer = setTimeout(function () { controller.abort(); }, 8000);

    fetch(primary, { signal: controller.signal })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        clearTimeout(timer);
        var url = d.acgurl || d.url;
        if (url) {
          saveCache(url);
          callback(url);
        } else {
          throw new Error('no url');
        }
      })
      .catch(function () {
        clearTimeout(timer);
        var fbController = new AbortController();
        var fbTimer = setTimeout(function () { fbController.abort(); }, 8000);
        fetch(fallback, { signal: fbController.signal })
          .then(function (r) { return r.json(); })
          .then(function (d) {
            clearTimeout(fbTimer);
            var url = d.url || null;
            if (url) saveCache(url);
            callback(url);
          })
          .catch(function () {
            clearTimeout(fbTimer);
            callback(null);
          });
      });
  }

  // ── DOM 初始化 ─────────────────────────────────────────────
  function init() {
    var container = document.getElementById('bg-shapes');
    if (!container) return;

    // 低功耗 / 省流 / 窄屏 / 触摸 / 减少动效：使用本地背景，复用小尺寸插画轮播。
    var saveData = navigator.connection && navigator.connection.saveData === true;
    var mem = navigator.deviceMemory;
    var cores = navigator.hardwareConcurrency;
    var lowPower = window.__lowPower === true
      || saveData
      || (typeof mem === 'number' ? mem <= 4 : (cores || 8) <= 4);
    var useLocalSky = lowPower
      || window.matchMedia('(max-width: 768px)').matches
      || window.matchMedia('(pointer: coarse)').matches
      || window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (useLocalSky) localSky = ['/images/dome-small.webp', '/images/sky-small.webp'];

    // 创建两个壁纸图层，置于 #bg-gradient-layer 之后，用于纯 GPU 交叉淡入淡出
    var imgA = document.createElement('div');
    var imgB = document.createElement('div');
    var baseImgStyle = [
      'position:absolute', 'inset:0',
      'background-size:cover',
      'background-position:center center',
      'transition:opacity ' + IMG_FADE + 'ms ease',
      'opacity:0',
    ].join(';');
    imgA.style.cssText = baseImgStyle;
    imgB.style.cssText = baseImgStyle;
    imgA.className = 'bg-wallpaper';
    imgB.className = 'bg-wallpaper';
    // 只有当前可见的壁纸层需要做缓慢漂移，隐藏层暂停动画，省掉一整层无用合成。
    imgA.style.animationPlayState = 'paused';
    imgB.style.animationPlayState = 'paused';

    var gradEl = document.getElementById('bg-gradient-layer');
    var insertRef = gradEl ? gradEl.nextSibling : container.firstChild;
    container.insertBefore(imgA, insertRef);
    container.insertBefore(imgB, insertRef);

    var currentLayer = imgA;
    var nextLayer    = imgB;

    // ── 应用壁纸到目标图层（离线程解码 + 无强制同步回流） ────
    function applyWallpaper(url, instant) {
      if (!url) return;
      var img = new Image();
      img.decoding = 'async';
      img.onload = function () {
        var reveal = function () {
          var fadeIn = nextLayer;
          var fadeOut = currentLayer;
          // 仅淡入淡出期间提升图层，结束后释放显存
          fadeIn.style.willChange = 'opacity';
          fadeOut.style.willChange = 'opacity';
          fadeIn.style.animationPlayState = 'running';
          fadeOut.style.animationPlayState = 'paused';
          nextLayer.style.backgroundImage = 'url(' + url + ')';
          nextLayer.style.backgroundSize = 'cover';
          nextLayer.style.opacity = '0';
          if (instant) {
            requestAnimationFrame(function () {
              nextLayer.style.opacity = String(IMG_OPACITY);
              currentLayer.style.opacity = '0';
              var tmp = currentLayer; currentLayer = nextLayer; nextLayer = tmp;
            });
          } else {
            requestAnimationFrame(function () {
              requestAnimationFrame(function () {
                nextLayer.style.opacity = String(IMG_OPACITY);
                currentLayer.style.opacity = '0';
                var tmp = currentLayer; currentLayer = nextLayer; nextLayer = tmp;
              });
            });
          }
          setTimeout(function () {
            fadeIn.style.willChange = 'auto';
            fadeOut.style.willChange = 'auto';
            // Release the hidden layer's decoded bitmap; it is re-applied on the next swap.
            fadeOut.style.backgroundImage = 'none';
          }, IMG_FADE + 120);
        };
        if (typeof img.decode === 'function') {
          img.decode().then(reveal, reveal);
        } else {
          reveal();
        }
      };
      img.src = url;
    }

    // ── 预加载下一张壁纸（提前下载图片，到点直接淡入） ────────
    var preloadedUrl = null;
    var preloading   = false;

    function preloadNext(callback) {
      if (preloading) return;
      preloading = true;
      fetchWallpaper(function (url) {
        preloading = false;
        if (!url) { callback && callback(null); return; }
        var img = new Image();
        img.onload = function () {
          preloadedUrl = url;
          callback && callback(url);
        };
        img.onerror = function () { callback && callback(null); };
        img.src = url;
      });
    }

    // ── 切换壁纸（标签页隐藏时跳过，回到前台再继续） ────────
    function switchImage() {
      if (document.hidden) return;
      if (preloadedUrl) {
        applyWallpaper(preloadedUrl, false);
        preloadedUrl = null;
      } else {
        fetchWallpaper(function (url) {
          if (url) applyWallpaper(url, false);
        });
      }
    }

    // ── 调度器 ──────────────────────────────────────────────
    function schedulePreload() {
      setTimeout(function () {
        if (!document.hidden) preloadNext(function () {});
      }, Math.max(0, IMG_INTERVAL - PRELOAD_LEAD));
    }

    function scheduleNext() {
      setTimeout(function () {
        switchImage();
        schedulePreload();
        scheduleNext();
      }, IMG_INTERVAL);
    }

    // ── 滚动 / 标签页隐藏时暂停漂移层 ──────────────────────
    var scrollPauseTimer = null;
    function pauseDrift() {
      container.classList.add('bg-scroll-active');
    }
    function scheduleDriftResume() {
      clearTimeout(scrollPauseTimer);
      scrollPauseTimer = setTimeout(function () {
        if (!document.hidden) container.classList.remove('bg-scroll-active');
      }, 160);
    }
    window.addEventListener('scroll', function () {
      pauseDrift();
      scheduleDriftResume();
    }, { passive: true });
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) {
        pauseDrift();
      } else {
        scheduleDriftResume();
      }
    });

    // ── 首次展示 ────────────────────────────────────────────
    var cached = getCached();
    if (!localSky && cached.url) {
      applyWallpaper(cached.url, true);
    } else {
      fetchWallpaper(function (url) {
        if (url) applyWallpaper(url, true);
      });
    }
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches && !saveData) {
      schedulePreload();
      scheduleNext();
    }
  }

  // 延迟 init，不影响首屏渲染
  if (window.requestIdleCallback) {
    requestIdleCallback(init, { timeout: 500 });
  } else {
    setTimeout(init, 200);
  }
})();
