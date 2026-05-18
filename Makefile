# Commands for formatting and linting
.PHONY: format lint

# Lint only staged Python files
lint:
	@files=$$(git diff --cached --name-only --diff-filter=ACM | grep '\.py$$'); \
	if [ -n "$$files" ]; then \
		if command -v flake8 >/dev/null 2>&1; then \
			echo "Linting staged Python files..."; \
			echo $$files | xargs flake8; \
		else \
			echo "Skipping lint: flake8 not installed in this env."; \
		fi; \
	else \
		echo "No Python files to lint."; \
	fi

# Format staged Python files (actual formatting, not checking)
format:
	@files=$$(git diff --cached --name-only --diff-filter=ACM | grep '\.py$$'); \
	if [ -n "$$files" ]; then \
		if command -v black >/dev/null 2>&1 && command -v isort >/dev/null 2>&1; then \
			echo "Formatting staged Python files..."; \
			echo $$files | xargs black; \
			echo $$files | xargs isort; \
		else \
			echo "Skipping format: black/isort not installed in this env."; \
		fi; \
	else \
		echo "No Python files to format."; \
	fi
