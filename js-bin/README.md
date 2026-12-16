# zeiban-bin-PLATFORM-ARCH

The native executable of [zeiban](https://github.com/ikenokazuki/zeiban) for PLATFORM-ARCH.

You do not install this package yourself. The `zeiban` npm package lists one such package per OS and CPU as an optional dependency, so npm installs only the one that fits your machine. When it is present, `zeiban` runs this executable; when it is missing (another OS or CPU, or `--omit=optional`), `zeiban` falls back to its WebAssembly build. The answers are almost the same; the executable is faster and uses less memory.

License: Apache-2.0.
