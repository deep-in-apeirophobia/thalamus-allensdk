{
  description = "AllenSDK Visual Behavior Neuropixels analysis environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs:
        let
          # allensdk 2.16.2 supports Python 3.8-3.11 only.
          python = pkgs.python311;

          # manylinux wheels dlopen these; they are not on NixOS' default loader path.
          runtimeLibs = with pkgs; [
            stdenv.cc.cc.lib # libstdc++ for scipy/scikit-image/simpleitk
            zlib
            openjpeg # glymur finds libopenjp2 via ctypes
            libGL # imageio/matplotlib backends
            glib
            expat
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [ python pkgs.uv pkgs.hdf5 ] ++ runtimeLibs;

            # uv.toml pins the resolution cutoff and disables uv's own CPython
            # downloads (those binaries do not run on NixOS).
            env.UV_PYTHON = python.interpreter;

            shellHook = ''
              export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath runtimeLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              export VIRTUAL_ENV="$PWD/.venv"
              export ALLENSDK_CACHE_DIR="$PWD/data/visual-behavior-neuropixels"
              export PYDEVD_DISABLE_FILE_VALIDATION=1 # silences ipykernel's frozen-modules warning

              if [ uv.lock -nt "$VIRTUAL_ENV/.synced" ]; then
                echo "==> uv sync"
                uv sync && touch "$VIRTUAL_ENV/.synced"
              fi

              export PATH="$VIRTUAL_ENV/bin:$PATH"
              mkdir -p "$ALLENSDK_CACHE_DIR"
            '';
          };
        });
    };
}
