fn main() {
    if std::env::args().any(|arg| arg == "--headless-smoke") {
        voxelvista::headless_smoke_check();
    } else {
        voxelvista::run();
    }
}
