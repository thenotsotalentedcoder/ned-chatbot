"""
Utility functions for graph operations in CSIT RAG system.
"""

import logging
from typing import Dict, List, Any, Set, Optional, Tuple
import networkx as nx

logger = logging.getLogger(__name__)

class GraphUtils:
    """Utility functions for knowledge graph operations."""
    
    @staticmethod
    def find_concept_clusters(graph: nx.Graph, min_cluster_size: int = 3) -> List[List[str]]:
        """Find clusters of related concepts in the knowledge graph."""
        
        try:
            # Use community detection to find clusters
            communities = nx.community.greedy_modularity_communities(graph)
            
            # Filter clusters by minimum size
            clusters = []
            for community in communities:
                if len(community) >= min_cluster_size:
                    clusters.append(list(community))
            
            logger.debug(f"Found {len(clusters)} concept clusters")
            return clusters
            
        except Exception as e:
            logger.error(f"Error finding concept clusters: {e}")
            return []
    
    @staticmethod
    def get_bridge_concepts(graph: nx.Graph) -> List[str]:
        """Find concepts that bridge different parts of the knowledge graph."""
        
        try:
            # Find articulation points (nodes whose removal increases connected components)
            bridges = list(nx.articulation_points(graph))
            
            logger.debug(f"Found {len(bridges)} bridge concepts")
            return bridges
            
        except Exception as e:
            logger.error(f"Error finding bridge concepts: {e}")
            return []
    
    @staticmethod
    def calculate_concept_centrality(graph: nx.Graph) -> Dict[str, float]:
        """Calculate centrality measures for all concepts."""
        
        try:
            # Calculate different centrality measures
            degree_centrality = nx.degree_centrality(graph)
            betweenness_centrality = nx.betweenness_centrality(graph)
            closeness_centrality = nx.closeness_centrality(graph)
            
            # Combine centralities with weights
            combined_centrality = {}
            for node in graph.nodes():
                combined = (
                    0.4 * degree_centrality.get(node, 0) +
                    0.3 * betweenness_centrality.get(node, 0) +
                    0.3 * closeness_centrality.get(node, 0)
                )
                combined_centrality[node] = combined
            
            logger.debug(f"Calculated centrality for {len(combined_centrality)} concepts")
            return combined_centrality
            
        except Exception as e:
            logger.error(f"Error calculating concept centrality: {e}")
            return {}
    
    @staticmethod
    def find_shortest_conceptual_path(graph: nx.Graph, 
                                    source_concepts: List[str], 
                                    target_concepts: List[str]) -> Optional[List[str]]:
        """Find the shortest path between two sets of concepts."""
        
        try:
            shortest_path = None
            min_length = float('inf')
            
            # Try all combinations of source and target concepts
            for source in source_concepts:
                if source not in graph:
                    continue
                    
                for target in target_concepts:
                    if target not in graph:
                        continue
                    
                    try:
                        path = nx.shortest_path(graph, source, target)
                        if len(path) < min_length:
                            min_length = len(path)
                            shortest_path = path
                    except nx.NetworkXNoPath:
                        continue
            
            if shortest_path:
                logger.debug(f"Found conceptual path of length {len(shortest_path)}")
            
            return shortest_path
            
        except Exception as e:
            logger.error(f"Error finding conceptual path: {e}")
            return None
    
    @staticmethod
    def get_concept_neighborhood(graph: nx.Graph, 
                               concept: str, 
                               radius: int = 2) -> Set[str]:
        """Get all concepts within a given radius of a target concept."""
        
        if concept not in graph:
            return set()
        
        try:
            # Use ego graph to get neighborhood
            ego_graph = nx.ego_graph(graph, concept, radius=radius)
            neighborhood = set(ego_graph.nodes()) - {concept}  # Exclude the center concept
            
            logger.debug(f"Found {len(neighborhood)} concepts in radius {radius} of {concept}")
            return neighborhood
            
        except Exception as e:
            logger.error(f"Error getting concept neighborhood: {e}")
            return set()
    
    @staticmethod
    def calculate_semantic_similarity(graph: nx.Graph, 
                                    concept1: str, 
                                    concept2: str) -> float:
        """Calculate semantic similarity between two concepts based on graph structure."""
        
        if concept1 not in graph or concept2 not in graph:
            return 0.0
        
        if concept1 == concept2:
            return 1.0
        
        try:
            # Get neighborhoods for both concepts
            neighbors1 = set(graph.neighbors(concept1))
            neighbors2 = set(graph.neighbors(concept2))
            
            # Calculate Jaccard similarity of neighborhoods
            intersection = len(neighbors1 & neighbors2)
            union = len(neighbors1 | neighbors2)
            
            if union == 0:
                jaccard_similarity = 0.0
            else:
                jaccard_similarity = intersection / union
            
            # Calculate path-based similarity
            try:
                path_length = nx.shortest_path_length(graph, concept1, concept2)
                path_similarity = 1.0 / (1.0 + path_length)
            except nx.NetworkXNoPath:
                path_similarity = 0.0
            
            # Combine similarities
            combined_similarity = 0.6 * jaccard_similarity + 0.4 * path_similarity
            
            return combined_similarity
            
        except Exception as e:
            logger.error(f"Error calculating semantic similarity: {e}")
            return 0.0
    
    @staticmethod
    def suggest_related_concepts(graph: nx.Graph, 
                               current_concepts: List[str], 
                               exclude_concepts: Set[str] = None,
                               max_suggestions: int = 5) -> List[Tuple[str, float]]:
        """Suggest related concepts that might be relevant."""
        
        if exclude_concepts is None:
            exclude_concepts = set()
        
        suggestions = {}
        
        try:
            for concept in current_concepts:
                if concept not in graph:
                    continue
                
                # Get related concepts with their relationship strengths
                related = graph.neighbors(concept)
                
                for related_concept in related:
                    if related_concept in exclude_concepts:
                        continue
                    
                    # Get edge weight/strength
                    edge_data = graph.edges[concept, related_concept]
                    strength = edge_data.get('strength', 0.5)
                    
                    # Accumulate suggestion scores
                    if related_concept in suggestions:
                        suggestions[related_concept] += strength
                    else:
                        suggestions[related_concept] = strength
            
            # Sort by score and return top suggestions
            sorted_suggestions = sorted(suggestions.items(), key=lambda x: x[1], reverse=True)
            
            logger.debug(f"Generated {len(sorted_suggestions)} concept suggestions")
            return sorted_suggestions[:max_suggestions]
            
        except Exception as e:
            logger.error(f"Error suggesting related concepts: {e}")
            return []
    
    @staticmethod
    def analyze_conversation_flow(graph: nx.Graph, 
                                conversation_path: List[str]) -> Dict[str, Any]:
        """Analyze the flow of concepts through a conversation."""
        
        if len(conversation_path) < 2:
            return {'status': 'insufficient_data'}
        
        try:
            analysis = {
                'path_length': len(conversation_path),
                'unique_concepts': len(set(conversation_path)),
                'transitions': [],
                'flow_coherence': 0.0,
                'topic_jumps': 0,
                'total_distance': 0
            }
            
            # Analyze transitions between consecutive concepts
            for i in range(len(conversation_path) - 1):
                current = conversation_path[i]
                next_concept = conversation_path[i + 1]
                
                if current in graph and next_concept in graph:
                    try:
                        distance = nx.shortest_path_length(graph, current, next_concept)
                        analysis['transitions'].append({
                            'from': current,
                            'to': next_concept,
                            'distance': distance
                        })
                        analysis['total_distance'] += distance
                        
                        # Count topic jumps (distance > 2)
                        if distance > 2:
                            analysis['topic_jumps'] += 1
                            
                    except nx.NetworkXNoPath:
                        # No path between concepts - major topic jump
                        analysis['transitions'].append({
                            'from': current,
                            'to': next_concept,
                            'distance': float('inf')
                        })
                        analysis['topic_jumps'] += 1
            
            # Calculate flow coherence (lower distance = higher coherence)
            if len(analysis['transitions']) > 0:
                finite_distances = [t['distance'] for t in analysis['transitions'] 
                                  if t['distance'] != float('inf')]
                if finite_distances:
                    avg_distance = sum(finite_distances) / len(finite_distances)
                    analysis['flow_coherence'] = 1.0 / (1.0 + avg_distance)
            
            logger.debug(f"Analyzed conversation flow: {analysis['flow_coherence']:.2f} coherence")
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing conversation flow: {e}")
            return {'status': 'error', 'message': str(e)}
    
    @staticmethod
    def find_missing_connections(graph: nx.Graph, 
                               discussed_concepts: List[str]) -> List[Tuple[str, str, List[str]]]:
        """Find potentially missing connections between discussed concepts."""
        
        missing_connections = []
        
        try:
            # Look for concepts that could bridge gaps between discussed concepts
            for i, concept1 in enumerate(discussed_concepts):
                for concept2 in discussed_concepts[i+1:]:
                    if concept1 not in graph or concept2 not in graph:
                        continue
                    
                    # Check if they're directly connected
                    if not graph.has_edge(concept1, concept2):
                        try:
                            # Find shortest path
                            path = nx.shortest_path(graph, concept1, concept2)
                            if len(path) <= 4:  # Only suggest if path is reasonable
                                bridge_concepts = path[1:-1]  # Exclude start and end
                                missing_connections.append((concept1, concept2, bridge_concepts))
                        except nx.NetworkXNoPath:
                            continue
            
            logger.debug(f"Found {len(missing_connections)} potential missing connections")
            return missing_connections
            
        except Exception as e:
            logger.error(f"Error finding missing connections: {e}")
            return []
    
    @staticmethod
    def export_subgraph_for_visualization(graph: nx.Graph, 
                                        center_concepts: List[str], 
                                        radius: int = 2) -> Dict[str, Any]:
        """Export a subgraph around given concepts for visualization."""
        
        try:
            # Create subgraph with all neighborhoods
            subgraph_nodes = set()
            for concept in center_concepts:
                if concept in graph:
                    neighborhood = GraphUtils.get_concept_neighborhood(graph, concept, radius)
                    subgraph_nodes.update(neighborhood)
                    subgraph_nodes.add(concept)
            
            subgraph = graph.subgraph(subgraph_nodes)
            
            # Prepare data for visualization
            viz_data = {
                'nodes': [
                    {
                        'id': node,
                        'concept': graph.nodes[node].get('concept', node),
                        'category': graph.nodes[node].get('category', 'unknown'),
                        'weight': graph.nodes[node].get('weight', 0.5),
                        'is_center': node in center_concepts
                    }
                    for node in subgraph.nodes()
                ],
                'edges': [
                    {
                        'source': source,
                        'target': target,
                        'relationship_type': data.get('relationship_type', 'related'),
                        'strength': data.get('strength', 0.5)
                    }
                    for source, target, data in subgraph.edges(data=True)
                ],
                'stats': {
                    'nodes': len(subgraph.nodes()),
                    'edges': len(subgraph.edges()),
                    'center_concepts': center_concepts,
                    'radius': radius
                }
            }
            
            logger.debug(f"Exported subgraph with {len(viz_data['nodes'])} nodes")
            return viz_data
            
        except Exception as e:
            logger.error(f"Error exporting subgraph: {e}")
            return {'nodes': [], 'edges': [], 'stats': {}}
    
    @staticmethod
    def validate_graph_structure(graph: nx.Graph) -> Dict[str, Any]:
        """Validate the structure and integrity of the knowledge graph."""
        
        try:
            validation = {
                'is_connected': nx.is_connected(graph),
                'num_components': nx.number_connected_components(graph),
                'has_isolated_nodes': len(list(nx.isolates(graph))) > 0,
                'isolated_nodes': list(nx.isolates(graph)),
                'average_clustering': nx.average_clustering(graph),
                'diameter': None,
                'node_validation': {'valid': 0, 'invalid': 0},
                'edge_validation': {'valid': 0, 'invalid': 0}
            }
            
            # Calculate diameter if graph is connected
            if validation['is_connected']:
                validation['diameter'] = nx.diameter(graph)
            
            # Validate nodes
            for node, data in graph.nodes(data=True):
                if 'category' in data and 'weight' in data:
                    validation['node_validation']['valid'] += 1
                else:
                    validation['node_validation']['invalid'] += 1
            
            # Validate edges
            for source, target, data in graph.edges(data=True):
                if 'relationship_type' in data and 'strength' in data:
                    validation['edge_validation']['valid'] += 1
                else:
                    validation['edge_validation']['invalid'] += 1
            
            logger.info(f"Graph validation completed: {validation}")
            return validation
            
        except Exception as e:
            logger.error(f"Error validating graph structure: {e}")
            return {'status': 'error', 'message': str(e)}