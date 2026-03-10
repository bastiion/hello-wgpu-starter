# ─── hello-wgpu-starter Makefile ─────────────────────────────────────────────
#
# Targets:
#   make install      install web dependencies via bun
#   make build        compile Rust → WebAssembly (release, optimised)
#   make build-dev    compile Rust → WebAssembly (debug, fast compile)
#   make dev          start the Vite dev server  (localhost:5173)
#   make watch        watch Rust source, recompile on every change
#   make start        install + build + start dev server  (first run)
#   make clean        remove all build artefacts
#
# Typical workflow:
#   Terminal 1:  make watch      (auto-recompiles Rust on save)
#   Terminal 2:  make dev        (hot-reloading Vite dev server)
# ─────────────────────────────────────────────────────────────────────────────

# wasm-pack output directory — Vite imports the JS bindings from here
PKG := web/pkg

.PHONY: all install build build-dev dev watch start clean

all: install build

# ── Install web dependencies ──────────────────────────────────────────────────
install:
	cd web && bun install

# ── Compile Rust → WebAssembly (release) ──────────────────────────────────────
# --release:      enables optimisations, produces a smaller .wasm binary
# --target web:   outputs standard ES modules (import init from './pkg/...')
# --out-dir:      where wasm-pack puts the generated JS + .wasm files
build:
	wasm-pack build --release --target web --out-dir $(PKG)

# ── Compile Rust → WebAssembly (dev, no optimisations) ───────────────────────
# Use this during development for faster iteration — skips wasm-opt.
build-dev:
	wasm-pack build --dev --target web --out-dir $(PKG)

# ── Start the Vite dev server ─────────────────────────────────────────────────
# Open http://localhost:5173 in your browser.
# Run `make watch` in a second terminal for live Rust → WASM recompilation.
dev:
	cd web && bun run dev

# ── Watch: recompile Rust on every file change ────────────────────────────────
# cargo-watch runs wasm-pack build whenever a .rs or .wgsl file changes.
# Pair with `make dev` in another terminal — Vite picks up the new .wasm
# automatically (it watches the web/pkg/ directory).
watch:
	cargo watch \
	  --watch src \
	  --shell "wasm-pack build --dev --target web --out-dir $(PKG)"

# ── First-run convenience target ──────────────────────────────────────────────
start: install build dev

# ── Clean all build artefacts ─────────────────────────────────────────────────
clean:
	rm -rf $(PKG) target web/node_modules
