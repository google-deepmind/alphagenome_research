# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AlphaGenome model."""

from collections.abc import Mapping

from alphagenome import typing
from alphagenome.models.v1 import dna_model
from alphagenome_research.v1.model import attention
from alphagenome_research.v1.model import convolutions
from alphagenome_research.v1.model import embeddings as embeddings_module
from alphagenome_research.v1.model import heads as heads_module
from alphagenome_research.v1.model import layers
from alphagenome_research.v1.model import schemas
from alphagenome_research.v1.model import splicing
from alphagenome_research.v1.model.metadata import metadata as metadata_lib
import haiku as hk
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PyTree, Shaped  # pylint: disable=g-importing-member, g-multiple-import

DEFAULT_NUM_SPLICE_SITES = 512
DEFAULT_SPLICE_SITE_THRESHOLD = 0.1


class SequenceEncoder(hk.Module):
  """Encodes a sequence of DNA into embeddings."""

  @typing.jaxtyped
  def __call__(
      self,
      dna_sequence: Float[Array, 'B S 4'],
      *,
      is_training: bool,
      remat: bool = False,
  ) -> tuple[Float[Array, 'B S//128 D'], dict[str, Array]]:
    intermediates = {}
    embed = layers.maybe_hk_remat(
        convolutions.DnaEmbedder(), remat, static_argnames=('is_training',)
    )
    x = embed(dna_sequence, is_training=is_training)
    intermediates['bin_size_1'] = x
    x = layers.pool(x)
    for block_idx, bin_size in enumerate([2, 4, 8, 16, 32, 64]):
      block = layers.maybe_hk_remat(
          convolutions.DownResBlock(f'downres_block_{block_idx}'),
          remat,
          static_argnames=('is_training',),
      )
      x = block(x, is_training=is_training)
      intermediates[f'bin_size_{bin_size}'] = x
      x = layers.pool(x)
    return x, intermediates


class SequenceDecoder(hk.Module):
  """Decodes a sequence of embeddings."""

  @typing.jaxtyped
  def __call__(
      self,
      x: Float[Array, 'B S D'],
      intermediates: dict[str, Array],
      *,
      is_training: bool,
      remat: bool = False,
  ) -> Float[Array, 'B S_final D_final']:
    for bin_size in [64, 32, 16, 8, 4, 2, 1]:
      block = layers.maybe_hk_remat(
          convolutions.UpResBlock(), remat, static_argnames=('is_training',)
      )
      x = block(
          x, intermediates[f'bin_size_{bin_size}'], is_training=is_training
      )
    return x


def _transformer_layer(
    x: Float[Array, 'B S C'],
    pair_x: Float[Array, 'B S//16 S//16 F'] | None,
    *,
    is_training: bool,
    update_pair: bool,
) -> tuple[Float[Array, 'B S C'], Float[Array, 'B S//16 S//16 F'] | None]:
  """Transformer layer with optional pairwise updates."""
  if update_pair:
    pair_x = attention.PairUpdateBlock()(x, pair_x)
  mha_bias = attention.AttentionBiasBlock()(pair_x, is_training)
  x = x + attention.MHABlock()(x, mha_bias, is_training=is_training)
  x = x + attention.MLPBlock()(x, is_training=is_training)
  return x, pair_x


class TransformerTower(hk.Module):
  """Transformer tower with interleaved pairwise updates."""

  @typing.jaxtyped
  def __call__(
      self,
      x: Float[Array, 'B S C'],
      *,
      is_training: bool,
      remat: bool = False,
  ) -> tuple[Float[Array, 'B S C'], Float[Array, 'B S//16 S//16 F'] | None]:
    pair_x = None
    layer = layers.maybe_hk_remat(
        _transformer_layer,
        remat,
        static_argnames=('is_training', 'update_pair'),
    )
    for i in range(9):
      x, pair_x = layer(
          x, pair_x, is_training=is_training, update_pair=i % 2 == 0
      )
    return x, pair_x


class AlphaGenome(hk.Module):
  """Main AlphaGenome model.

  The model architecture consists of a sequence encoder, a transformer tower,
  and a sequence decoder. The output of the decoder is used to generate
  embeddings at 1bp resolution, while the output of the transformer tower
  is used to generate embeddings at 128bp resolution and pair embeddings.
  These embeddings are then passed to various heads to make predictions.
  """

  def __init__(
      self,
      output_metadata: Mapping[
          dna_model.Organism, metadata_lib.AlphaGenomeOutputMetadata
      ],
      *,
      num_splice_sites: int = DEFAULT_NUM_SPLICE_SITES,
      splice_site_threshold: float = DEFAULT_SPLICE_SITE_THRESHOLD,
      freeze_trunk_embeddings: bool = False,
      num_organisms: int = 2,
      remat: bool = False,
      name: str | None = None,
  ):
    """Initializes the AlphaGenome model.

    Args:
      output_metadata: Metadata for the output tracks for each organism.
      num_splice_sites: The maximum number of splice sites that are extracted
        from the splice site classification predictions.
      splice_site_threshold: The threshold to use for splice site prediction.
      freeze_trunk_embeddings: Whether to stop the gradient to the embeddings.
        This is useful for training only the heads in fine-tuning.
      num_organisms: The number of organisms. This is used to initialize the
        organism embedding layer. Default is 2, for human and mouse. Leave at 2
        to load pre-trained weights.
      remat: Whether to apply gradient checkpointing to the trunk blocks.
      name: The name of the module.
    """

    super().__init__(name=name or 'alphagenome')
    self._output_metadata = output_metadata
    self._num_splice_sites = num_splice_sites
    self._splice_site_threshold = splice_site_threshold
    self._freeze_trunk_embeddings = freeze_trunk_embeddings
    self._num_organisms = num_organisms
    self._remat = remat
    self._heads: dict[heads_module.HeadName, heads_module.Head] = {}
    self._head_configs: dict[heads_module.HeadName, heads_module.HeadConfig] = (
        {}
    )
    for head in heads_module.HeadName:
      head_config = heads_module.get_head_config(head)
      output_type = head_config.output_type
      organisms_with_metadata = [
          organism
          for organism, metadata in output_metadata.items()
          if metadata.get(output_type) is not None
      ]
      if not organisms_with_metadata:
        # None of the organisms have metadata for this output type. Skip.
        continue
      missing_organisms = set(self._output_metadata.keys()) - set(
          organisms_with_metadata
      )
      if missing_organisms:
        raise ValueError(
            f'No metadata found for output type "{output_type.name}" for the'
            f' following organisms: {missing_organisms}. We expect the same set'
            ' of output types for all organisms. Use padding to account for'
            ' missing tracks.'
        )
      self._heads[head] = heads_module.create_head(
          head_config,
          self._output_metadata,
          num_organisms=num_organisms,
      )
      self._head_configs[head] = head_config

  @hk.name_like('__call__')
  def predict_junctions(
      self,
      trunk_embeddings: Float[Array, 'B S D'],
      splice_site_positions: Int[Array, 'B 4 K'],
      organism_index: Int[Array, 'B'],
  ) -> PyTree[Float[Array, 'B ...'] | None]:
    """Predicts splice site junctions from embeddings and splice site positions.

    Args:
      trunk_embeddings: The trunk embeddings to use for predictions.
      splice_site_positions: The splice site positions. Format: [batch, 4,
        num_splice_sites] with order: [donor_pos_idx, accept_pos_idx,
        donor_neg_idx, accept_neg_idx]
      organism_index: The organism index.

    Returns:
      The predictions for splice site junctions.
    """
    junction_head = self._heads.get(heads_module.HeadName.SPLICE_SITES_JUNCTION)
    if junction_head is None:
      raise ValueError('Junction head is not supported by this model.')
    with hk.name_scope('head'):
      return junction_head(
          embeddings_module.Embeddings(embeddings_1bp=trunk_embeddings),
          organism_index,
          splice_site_positions=splice_site_positions,
      )

  @hk.name_like('__call__')
  def forward_trunk(
      self,
      dna_sequence: Float[Array, 'B S 4'],
      organism_index: Int[Array, 'B'],
      *,
      is_training: bool = False,
  ) -> embeddings_module.Embeddings:
    """Encodes a sequence of DNA and makes predictions for various heads.

    Args:
      dna_sequence: The sequence of DNA to encode.
      organism_index: The organism index.
      is_training: Whether the model is in training mode.

    Returns:
      A tuple of (predictions, embeddings), where predictions is a dictionary
      of predictions for various heads.
    """
    trunk, intermediates = SequenceEncoder()(
        dna_sequence, is_training=is_training, remat=self._remat
    )
    if self._num_organisms >= 1:
      organism_embedding_trunk = embeddings_module.create_default_embedding(
          self._num_organisms, trunk.shape[-1]
      )(organism_index)
      trunk += organism_embedding_trunk[:, None, :]
    trunk, pair_activations = TransformerTower()(
        trunk, is_training=is_training, remat=self._remat
    )

    x = SequenceDecoder()(
        trunk, intermediates, is_training=is_training, remat=self._remat
    )

    embeddings_128bp = embeddings_module.OutputEmbedder(self._num_organisms)(
        trunk, organism_index, is_training=is_training
    )
    # The 1bp embedder holds four [B, L, 2D] tensors live at once, which makes
    # it the largest single transient at long sequence lengths.
    embed_1bp = layers.maybe_hk_remat(
        embeddings_module.OutputEmbedder(self._num_organisms),
        self._remat,
        static_argnames=('is_training',),
    )
    embeddings_1bp = embed_1bp(
        x, organism_index, skip_x=embeddings_128bp, is_training=is_training
    )
    embeddings_pair = embeddings_module.OutputPair(self._num_organisms)(
        pair_activations, organism_index
    )

    embeddings = embeddings_module.Embeddings(
        embeddings_1bp=embeddings_1bp,
        embeddings_128bp=embeddings_128bp,
        embeddings_pair=embeddings_pair,
    )
    if self._freeze_trunk_embeddings:
      embeddings = jax.lax.stop_gradient(embeddings)
    return embeddings

  @hk.name_like('__call__')
  def forward_heads(
      self,
      embeddings: embeddings_module.Embeddings,
      organism_index: Int[Array, 'B'],
  ) -> PyTree[Float[Array, 'B ...']]:
    """Computes predictions for various heads from embeddings."""
    predictions: PyTree[Float[Array, 'B ...']] = {
        'embeddings_1bp': embeddings.embeddings_1bp,
    }
    with hk.name_scope('head'):
      for head_name, head_fn in self._heads.items():
        if head_name == heads_module.HeadName.SPLICE_SITES_JUNCTION:
          # This head is handled separately (see below).
          continue
        predictions[head_name.value] = head_fn(
            embeddings,
            organism_index,
        )

    # Handle the splice junction head separately. It requires splice site
    # positions as input, which are derived from the splice site
    # classification predictions.
    if (
        junction_head := heads_module.HeadName.SPLICE_SITES_JUNCTION
    ) in self._heads:
      if heads_module.HeadName.SPLICE_SITES_CLASSIFICATION not in self._heads:
        raise ValueError(
            'SPLICE_SITES_CLASSIFICATION head is required for junctions'
            ' predictions.'
        )
      splice_sites_probabilities = predictions[
          heads_module.HeadName.SPLICE_SITES_CLASSIFICATION.value
      ]['predictions']
      splice_site_positions = splicing.generate_splice_site_positions(
          splice_sites_probabilities,
          alt=None,
          splice_sites=None,
          k=self._num_splice_sites,
          pad_to_length=self._num_splice_sites,
          threshold=self._splice_site_threshold,
      )
      assert isinstance(embeddings.embeddings_1bp, Array)
      predictions[junction_head.value] = self.predict_junctions(
          embeddings.embeddings_1bp, splice_site_positions, organism_index
      )
    return predictions

  @typing.jaxtyped
  def __call__(
      self,
      dna_sequence: Float[Array, 'B S 4'],
      organism_index: Int[Array, 'B'],
  ) -> tuple[PyTree[Shaped[Array, 'B ...']], embeddings_module.Embeddings]:
    """Encodes a sequence of DNA and makes predictions for various heads.

    Args:
      dna_sequence: The sequence of DNA to encode.
      organism_index: The organism index.

    Returns:
      A tuple of (predictions, embeddings), where predictions is a dictionary
      of predictions for various heads.
    """
    embeddings = self.forward_trunk(dna_sequence, organism_index)
    predictions = self.forward_heads(embeddings, organism_index)
    return predictions, embeddings

  @typing.jaxtyped
  def loss(
      self, batch: schemas.DataBatch
  ) -> tuple[
      Float[Array, ''], PyTree[Float[Array, '']], PyTree[Shaped[Array, 'B ...']]
  ]:
    """Returns the loss for the model."""
    predictions, _ = self(
        jnp.asarray(batch.dna_sequence, copy=False),
        jnp.asarray(batch.get_organism_index(), copy=False),
    )
    total_loss, all_scalars = 0.0, {}
    for head_name, head_fn in self._heads.items():
      scalars = head_fn.loss(predictions[head_name.value], batch)
      all_scalars.update(
          {f'{head_name.value}_{k}': v for k, v in scalars.items()}
      )
      total_loss += self._head_configs[head_name].loss_weight * scalars['loss']
    return jnp.asarray(total_loss), all_scalars, predictions
