// Command alphatoezero serves the built teach/ site from files embedded in the
// binary. Put a TLS-terminating proxy in front for production.
package main

import (
	"context"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"errors"
	"flag"
	"io/fs"
	"log/slog"
	"mime"
	"net/http"
	"os"
	"os/signal"
	"regexp"
	"strings"
	"syscall"
	"time"
)

//go:embed all:dist
var embedded embed.FS

// Vite names built files like assets/index-BxY12abc.js.
var hashed = regexp.MustCompile(`^assets/.+[-.][A-Za-z0-9_-]{8}\.[a-z0-9]+$`)

func main() {
	addr := flag.String("addr", envOr("ADDR", ":8080"), "listen address")
	healthcheck := flag.Bool("healthcheck", false, "probe /healthz on -addr and exit (for container HEALTHCHECK)")
	flag.Parse()

	log := slog.New(slog.NewJSONHandler(os.Stdout, nil))

	if *healthcheck {
		os.Exit(probe(*addr))
	}

	// The distroless image has no /etc/mime.types, so set what the site needs.
	for ext, typ := range map[string]string{
		".wasm": "application/wasm",
		".onnx": "application/octet-stream",
		".mjs":  "text/javascript; charset=utf-8",
		".js":   "text/javascript; charset=utf-8",
		".css":  "text/css; charset=utf-8",
		".html": "text/html; charset=utf-8",
		".svg":  "image/svg+xml",
	} {
		if err := mime.AddExtensionType(ext, typ); err != nil {
			log.Error("mime", "ext", ext, "err", err)
			os.Exit(1)
		}
	}

	site, err := fs.Sub(embedded, "dist")
	if err != nil {
		log.Error("open embedded site", "err", err)
		os.Exit(1)
	}
	etags, err := hashFiles(site)
	if err != nil {
		log.Error("hash embedded site", "err", err)
		os.Exit(1)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("ok\n"))
	})
	mux.Handle("GET /", static(site, etags))

	srv := &http.Server{
		Addr:              *addr,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      60 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	go func() {
		log.Info("listening", "addr", *addr, "files", len(etags))
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Error("serve", "err", err)
			os.Exit(1)
		}
	}()

	<-ctx.Done()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Error("shutdown", "err", err)
	}
}

// static serves the site with an ETag per file. Hashed Vite output never
// changes, so it is cached forever. Unhashed files (vendored runtime, the model)
// are cached for a day and revalidated by ETag; HTML always revalidates.
func static(site fs.FS, etags map[string]string) http.Handler {
	files := http.FileServerFS(site)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("Referrer-Policy", "strict-origin-when-cross-origin")

		name := strings.TrimPrefix(r.URL.Path, "/")
		if name == "" || strings.HasSuffix(name, "/") {
			name += "index.html"
		}
		if tag, ok := etags[name]; ok {
			h.Set("ETag", tag)
		}
		switch {
		case hashed.MatchString(name):
			h.Set("Cache-Control", "public, max-age=31536000, immutable")
		case strings.HasPrefix(name, "vendor/") || strings.HasPrefix(name, "assets/"):
			h.Set("Cache-Control", "public, max-age=86400")
		default:
			h.Set("Cache-Control", "no-cache")
		}
		files.ServeHTTP(w, r)
	})
}

// hashFiles returns a strong ETag for every embedded file. Embedded files have
// no modification time, so this is what makes conditional requests work.
func hashFiles(site fs.FS) (map[string]string, error) {
	etags := map[string]string{}
	err := fs.WalkDir(site, ".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		b, err := fs.ReadFile(site, path)
		if err != nil {
			return err
		}
		sum := sha256.Sum256(b)
		etags[path] = `"` + hex.EncodeToString(sum[:8]) + `"`
		return nil
	})
	return etags, err
}

func probe(addr string) int {
	if strings.HasPrefix(addr, ":") {
		addr = "127.0.0.1" + addr
	}
	c := http.Client{Timeout: 2 * time.Second}
	resp, err := c.Get("http://" + addr + "/healthz")
	if err != nil {
		return 1
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 1
	}
	return 0
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
