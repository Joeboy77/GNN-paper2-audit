# Joern 0.2.5 as bundled with ReVeal (code-slicer/joern)
FROM eclipse-temurin:8-jdk-jammy
RUN apt-get update && apt-get install -y --no-install-recommends wget unzip python3 && rm -rf /var/lib/apt/lists/*
RUN wget -q https://services.gradle.org/distributions/gradle-4.10.3-bin.zip -O /tmp/g.zip \
 && unzip -q /tmp/g.zip -d /opt && rm /tmp/g.zip
ENV PATH=/opt/gradle-4.10.3/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends python3-distutils python3-setuptools && rm -rf /var/lib/apt/lists/*
COPY joern /opt/joern
WORKDIR /opt/joern
RUN gradle jar copyToLib -x test --no-daemon -Dorg.gradle.internal.http.socketTimeout=300000 -Dorg.gradle.internal.http.connectionTimeout=300000 && ls projects/extensions/joern-fuzzyc/build/libs/ projects/extensions/jpanlib/build/libs/
RUN find /root/.gradle/caches/modules-2 -name "*.jar" \( -name "antlr4*" -o -name "commons-cli*" -o -name "commons-csv*" -o -name "commons-lang3*" -o -name "org.abego.treelayout*" \) -exec cp -n {} projects/octopus/lib/ \; && ls projects/octopus/lib | grep -i -E "antlr|commons|treelayout"
WORKDIR /work
