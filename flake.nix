{
  description = "hello-wgpu-starter — learn wgpu GPU compute on images in the browser";

  inputs = {
    # Always pull the latest nixpkgs-unstable for fresh tooling
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

    # rust-overlay provides Rust toolchains that nixpkgs doesn't ship by default.
    # It lets us pick a specific channel (stable/beta/nightly) and add extra
    # targets (like wasm32-unknown-unknown) and components (rust-analyzer, etc.)
    rust-overlay = {
      url    = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, rust-overlay, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        overlays = [ (import rust-overlay) ];
        pkgs     = import nixpkgs { inherit system overlays; };

        # Stable Rust with the wasm32-unknown-unknown target.
        # That target is what wasm-pack compiles to — the browser cannot run
        # native binaries, but it can run WebAssembly produced for this target.
        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          targets    = [ "wasm32-unknown-unknown" ];
          extensions = [
            "rust-src"      # needed by rust-analyzer for go-to-definition
            "rust-analyzer"
            "clippy"
            "rustfmt"
          ];
        };
      in
      {
        devShells.default = pkgs.mkShell {
          name = "hello-wgpu-starter";

          packages = with pkgs; [
            # ── Rust toolchain ─────────────────────────────────────────────────
            rustToolchain     # rustc, cargo, rustfmt, clippy + wasm32 target

            # ── WebAssembly tooling ────────────────────────────────────────────
            wasm-pack         # compiles the Rust crate → .wasm + JS bindings
            #                   internally runs wasm-bindgen and wasm-opt

            # ── Web frontend ───────────────────────────────────────────────────
            bun               # JS runtime, package manager, and bundler.
            #                   `bun install` replaces npm install.
            #                   Vite (the dev server) is installed via bun.

            # ── Build & DX ─────────────────────────────────────────────────────
            gnumake           # the `make` command for our Makefile
            cargo-watch       # `cargo watch` — recompiles on file change
          ];

          shellHook = ''
            echo ""
            echo "  ╔═══════════════════════════════════════════════╗"
            echo "  ║        hello-wgpu-starter  dev shell          ║"
            echo "  ╠═══════════════════════════════════════════════╣"
            echo "  ║  make install   install web deps (bun)        ║"
            echo "  ║  make build     compile Rust → WebAssembly    ║"
            echo "  ║  make dev       start Vite dev server         ║"
            echo "  ║  make watch     watch + recompile on change   ║"
            echo "  ║  make start     install + build + dev server  ║"
            echo "  ╚═══════════════════════════════════════════════╝"
            echo ""
          '';
        };
      }
    );
}
