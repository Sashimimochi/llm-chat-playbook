REAL_USER := $(if $(SUDO_USER),$(SUDO_USER),$(USER))
REAL_HOME := $(shell eval echo ~$(REAL_USER))

setup:
	cp .env.example .env

install-skills:
	git clone https://github.com/farmage/opencode-skills.git
	bash opencode-skills/install.sh --local
	rm -rf opencode-skills

launch:
	docker compose up -d ollama
	docker compose run --rm ollama-init
	cp $(REAL_HOME)/.gitconfig .gitconfig
	@make launch-opencode

launch-opencode:
	docker compose run --rm opencode

all:
	@make setup
	@make install-skills
	@make launch

down:
	docker compose down --remove-orphans

clean:
	@make down
	docker system prune -f
	rm .gitconfig
