# Spark image for the Step 5 runners: Spark 3.5.10, Java 17, Python 3.10.12 (Ubuntu 22.04),
# the Kafka connector, and the project's Python packages at the versions used in Steps 1-4.
FROM apache/spark:3.5.10-scala2.12-java17-python3-ubuntu

USER root

# Kafka source for Structured Streaming: the connector and its runtime dependencies,
# at the versions spark-sql-kafka 3.5.10 declares, checked against Maven Central's SHA-1.
ARG MAVEN=https://repo1.maven.org/maven2
ADD --chmod=644 ${MAVEN}/org/apache/spark/spark-sql-kafka-0-10_2.12/3.5.10/spark-sql-kafka-0-10_2.12-3.5.10.jar /opt/spark/jars/
ADD --chmod=644 ${MAVEN}/org/apache/spark/spark-token-provider-kafka-0-10_2.12/3.5.10/spark-token-provider-kafka-0-10_2.12-3.5.10.jar /opt/spark/jars/
ADD --chmod=644 ${MAVEN}/org/apache/kafka/kafka-clients/3.4.1/kafka-clients-3.4.1.jar /opt/spark/jars/
ADD --chmod=644 ${MAVEN}/org/apache/commons/commons-pool2/2.11.1/commons-pool2-2.11.1.jar /opt/spark/jars/
RUN cd /opt/spark/jars && printf '%s\n' \
    "fa0b92857d4e9067955815660f7c8a3b17a1b6f1  spark-sql-kafka-0-10_2.12-3.5.10.jar" \
    "30acb4f0a3bda5b9a90b634495b1046baa382300  spark-token-provider-kafka-0-10_2.12-3.5.10.jar" \
    "a2f55251deb3d31a21903a0cfbd4d1fa6b7463ca  kafka-clients-3.4.1.jar" \
    "8970fd110c965f285ed4c6e40be7630c62db6f68  commons-pool2-2.11.1.jar" | sha1sum -c -

COPY docker/spark/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements.txt

# Working space for model state and Spark checkpoints (a named volume; fast Linux disk).
RUN mkdir /work && chown spark:spark /work

USER spark
ENV PYTHONPATH=/app BD24_DATA=/data OMP_NUM_THREADS=1 PYTHONHASHSEED=0
WORKDIR /app
