(function () {
  const MODELS = [
    { key: "acmaudio", name: "ACMAudio (ours)", ours: true },
    { key: "acfoley", name: "AC-Foley" },
    { key: "controlfoley", name: "ControlFoley" },
  ];
  const state = { setting: "interclass", domain: "all" };
  const list = document.getElementById("sample-list");
  let samples = [];

  const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  function el(tag, attrs, children) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else n.setAttribute(k, v);
    }
    (children || []).forEach((c) => n.appendChild(c));
    return n;
  }

  function video(src, poster) {
    return el("video", { src, poster, controls: "", preload: "none", playsinline: "" });
  }

  function card(s, i) {
    const head = el("div", { class: "sample-head" }, [
      el("span", { class: "idx", text: "#" + (i + 1) }),
      el("span", { class: "pair" }, [
        el("span", { class: "lbl", text: "Video" }),
        el("b", { text: cap(s.video_label) }),
        el("span", { class: "arrow", text: "←" }),
        el("span", { class: "lbl", text: "Reference" }),
        el("b", { text: cap(s.ref_label) }),
      ]),
      el("span", { class: "tag", text: s.domain }),
    ]);

    const inputs = el("div", { class: "inputs" }, [
      el("div", { class: "cell" }, [
        el("div", { class: "cell-title", text: "Original video (for comparison, not a model input)" }),
        video(s.gt, s.poster),
      ]),
      el("div", { class: "cell ref" }, [
        el("div", { class: "cell-title", text: "Reference audio (condition)" }),
        el("audio", { src: s.ref, controls: "", preload: "none" }),
        el("p", { class: "hint", text: "Video and reference audio are the only inputs. No text prompt is used." }),
      ]),
    ]);

    const outs = el(
      "div",
      { class: "outputs" },
      MODELS.map((m) =>
        el("div", { class: "cell" + (m.ours ? " ours" : "") }, [
          el("div", { class: "cell-title", text: m.name }),
          video(s.outputs[m.key], s.poster),
        ])
      )
    );

    return el("article", { class: "sample" }, [head, inputs, outs]);
  }

  function render() {
    list.querySelectorAll("video,audio").forEach((m) => m.pause());
    list.replaceChildren();
    samples
      .filter((s) => s.setting === state.setting && (state.domain === "all" || s.domain === state.domain))
      .forEach((s, i) => list.appendChild(card(s, i)));
  }

  function bindGroup(selector, key, attr) {
    const btns = document.querySelectorAll(selector);
    btns.forEach((b) =>
      b.addEventListener("click", () => {
        btns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state[key] = b.dataset[attr];
        render();
      })
    );
  }
  bindGroup(".tab", "setting", "setting");
  bindGroup(".chip", "domain", "domain");

  // Only one player at a time, so synchronization can be judged cleanly.
  document.addEventListener(
    "play",
    (e) => {
      document.querySelectorAll("video,audio").forEach((m) => {
        if (m !== e.target) m.pause();
      });
    },
    true
  );

  // Figures whose image files are not added yet show a placeholder box.
  document.querySelectorAll("figure.placeholder").forEach((f) => {
    const img = new Image();
    img.alt = f.querySelector("figcaption").textContent.slice(0, 120);
    img.loading = "lazy";
    img.onload = () => {
      f.classList.remove("placeholder");
      f.insertBefore(img, f.firstChild);
    };
    img.onerror = () => {
      f.insertBefore(el("div", { class: "ph-box", text: "Figure coming soon" }), f.firstChild);
    };
    img.src = f.dataset.src;
  });

  const copy = document.querySelector(".bib .copy");
  copy.addEventListener("click", () => {
    navigator.clipboard.writeText(document.querySelector(".bib code").textContent).then(() => {
      copy.textContent = "Copied";
      setTimeout(() => (copy.textContent = "Copy"), 1500);
    });
  });

  fetch("samples.json")
    .then((r) => r.json())
    .then((d) => {
      samples = d;
      render();
    })
    .catch(() => {
      list.textContent = "Could not load samples.json.";
    });
})();
